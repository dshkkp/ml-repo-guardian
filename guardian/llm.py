
import json
import time
from datetime import datetime
import httpx
from pydantic import BaseModel
from .config import ROOT, Settings

MODELS = {"mini": "openai/gpt-4o-mini", "haiku": "anthropic/claude-haiku-4.5", "sonnet": "anthropic/claude-sonnet-4.6"}

MODEL_PRICES = {
    "openai/gpt-4o-mini": (0.15, 0.60),
    "anthropic/claude-haiku-4.5": (1.00, 5.00),
    "anthropic/claude-sonnet-4.6": (3.00, 15.00)
}


def cache_marks(messages):
    result = [dict(message) for message in messages]
    for i in {0, len(result) - 1} if result else set():
        content = result[i].get("content")
        if isinstance(content, str) and content:
            result[i]["content"] = [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]
    return result


class LLMClient:
    def __init__(self, settings: Settings, http=None):
        self.settings = settings
        self.http = http or httpx.Client(timeout=180)
        self.calls = []
        self.log_path = ROOT / "logs" / "agent_model_calls.jsonl"
        self.eval_log_path = ROOT / "logs" / "eval_model_calls.jsonl"


    def check_budget(self, body, model_id, tag):
        if not tag.startswith("run/") or len(tag.split("/")) < 3:
            raise ValueError("Неверный тег запуска: нужен run/<id>/<role>")

        history = []
        for path in [self.log_path, self.eval_log_path]:
            if path.exists():
                history.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())

        today = datetime.now().astimezone().date().isoformat()
        task = "/".join(tag.split("/")[:2]) + "/"
        day_spent = sum(float(r.get("cost") or 0) for r in history if str(r.get("timestamp", "")).startswith(today))
        task_spent = sum(float(r.get("cost") or 0) for r in history if str(r.get("tag", "")).startswith(task))

        if model_id not in MODEL_PRICES:
            raise ValueError(f"Неизвестны тарифы модели: {model_id}")

        input_price, output_price = MODEL_PRICES[model_id]
        prompt_bytes = len(json.dumps(body, ensure_ascii=False).encode("utf-8"))
        reserve = max(0.02, (prompt_bytes * input_price * 1.5 + body["max_tokens"] * output_price) / 1_000_000)

        if task_spent + reserve > self.settings.task_budget:
            raise RuntimeError(f"Лимит задачи: потрачено ${task_spent:.4f}, резерв ${reserve:.4f}")
        if day_spent + reserve > self.settings.daily_budget:
            raise RuntimeError(f"Дневной лимит: потрачено ${day_spent:.4f}, резерв ${reserve:.4f}")

        return day_spent, task_spent, reserve


    def chat(self, messages, model, tag, tools=None, tool_choice=None, max_tokens=4000):
        model_id = MODELS.get(model, model)
        body = {"model": model_id, "temperature": 0, "max_tokens": max_tokens,
                "messages": cache_marks(messages) if model_id.startswith("anthropic/") else messages}
        if tools:
            body["tools"] = tools
        if tool_choice:
            body["tool_choice"] = tool_choice

        self.check_budget(body, model_id, tag)
        started = time.perf_counter()
        for attempt in range(5):
            try:
                response = self.http.post("https://openrouter.ai/api/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {self.settings.openrouter_api_key}",  "X-Title": "ML Repo Guardian"})
            except httpx.RequestError as error:
                if attempt == 4:
                    raise RuntimeError("Не удалось подключиться к OpenRouter") from error
            else:
                if response.status_code == 200:
                    data = response.json()
                    if data.get("choices"):
                        break
                    raise RuntimeError("OpenRouter вернул ответ без choices")
                if response.status_code in {400, 401, 403, 404} or attempt == 4:
                    raise RuntimeError(f"Ошибка OpenRouter: HTTP {response.status_code}")
            time.sleep(2 * (attempt + 1))

        usage = data.get("usage") or {}
        record = {"timestamp": datetime.now().astimezone().isoformat(), "tag": tag,
                  "model": next((name for name, value in MODELS.items() if value == model_id), model_id),
                  "prompt": usage.get("prompt_tokens") or 0,
                  "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                  "completion": usage.get("completion_tokens") or 0,
                  "cost": usage.get("cost") or 0.0,
                  "seconds": round(time.perf_counter() - started, 2)}

        self.calls.append(record)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        return data["choices"][0]["message"]

    def structured(self, messages, model, schema: type[BaseModel], tag):
        tool = {"type": "function", "function": {"name": "submit", "description": "Submit the result.",  "parameters": schema.model_json_schema()}}
        msg = self.chat(messages, model, tag, tools=[tool], tool_choice={"type": "function", "function": {"name": "submit"}})
        calls = msg.get("tool_calls") or []
        if not calls:
            raise ValueError("Модель не вернула структурированный ответ")
        return schema.model_validate_json(calls[0]["function"]["arguments"])

    def spent(self, prefix):
        return sum(call["cost"] for call in self.calls if call["tag"].startswith(prefix))

    def close(self):
        self.http.close()
