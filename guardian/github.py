
import asyncio
import hashlib
import json
import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from .config import ROOT
from .mcp_client import SandboxMCP

GITHUB_READ_TOOLS = {"list_issues", "issue_read", "get_file_contents", "search_code"}


def fingerprint(tools):
    result = {}
    for tool in tools:
        data = {"name": tool.name, "description": tool.description or "", "input_schema": tool.input_schema}
        canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        result[tool.name] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return result


def check_pins(tools):
    path = ROOT / "pins.json"
    if not path.is_file():
        raise FileNotFoundError("Не найден pins.json")

    expected = json.loads(path.read_text(encoding="utf-8"))
    current = fingerprint(tools)

    if current != expected:
        raise RuntimeError(
            f"Tool Pinning не пройден. Отсутствуют: {sorted(set(expected) - set(current))}; "
            f"лишние: {sorted(set(current) - set(expected))}; "
            f"изменены: {sorted(k for k in current.keys() & expected.keys() if current[k] != expected[k])}"
        )
    return True


class GitHubMCP(SandboxMCP):
    def __init__(self, token, url="http://127.0.0.1:8082", timeout=120):
        self.token = token
        super().__init__(url, timeout)

        try:
            available = {tool.name for tool in self.tools}
            if available != GITHUB_READ_TOOLS:
                raise RuntimeError(f"Неправильный набор GitHub-инструментов: {available}")
            check_pins(self.tools)
        except Exception:
            self.close()
            raise

    async def _connect(self):
        self.stop = asyncio.Event()
        headers = {
            "Authorization": f"Bearer {self.token}",
            "X-MCP-Tools": ",".join(sorted(GITHUB_READ_TOOLS)),
            "X-MCP-Readonly": "true"
        }
        try:
            async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(30.0, read=120.0), follow_redirects=False) as client:
                async with streamable_http_client(self.params, http_client=client) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        self.session = session
                        self.ready.set_result(True)
                        await self.stop.wait()
        except BaseException as error:
            if not self.ready.done():
                self.ready.set_exception(error)
            raise

    def call(self, name, args=None):
        if name not in GITHUB_READ_TOOLS:
            raise PermissionError(f"GitHub-инструмент запрещён: {name}")

        result = self._run(self.session.call_tool(name, arguments=args or {}))
        texts = [item.text for item in result.content if item.type == "text"]
        resources = [ item.resource.text for item in result.content
            if item.type == "resource" and getattr(item.resource, "text", None) is not None]

        if result.is_error:
            raise RuntimeError("\n".join(texts))
        return "\n".join(resources or texts)


def open_issues(gh, repo):
    owner, name = repo.split("/")
    raw = gh.call("list_issues", { "owner": owner, "repo": name, "state": "OPEN", "perPage": 100, "fields": ["number", "title", "body", "labels"]})
    data = json.loads(raw)
    issues = [{
        "number": item["number"],
        "title": item["title"],
        "body": item.get("body") or "",
        "labels": [label if isinstance(label, str) else label["name"]for label in item.get("labels") or []]} for item in data["issues"]]

    return sorted(issues, key=lambda item: item["number"])
