
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from uuid import uuid4

from .agents import AgentRunner
from .config import ROOT
from .mcp_client import CODER_TOOLS, REVIEWER_TOOLS, RoleTools, SANDBOX_IMAGE, open_sandbox


def exit_code(output):
    match = re.match(r"^exit code (\d+)", output.strip())
    return int(match.group(1)) if match else None


def action_for(verdict):
    if verdict.kind == "duplicate":
        return f"Предложить связать с Issue #{verdict.duplicate_of}" if verdict.duplicate_of else "Проверить возможный дубликат"

    actions = {
        "feature": "Передать запрос на функциональность для планирования",
        "documentation": "Подготовить изменения документации",
        "needs_info": "Запросить шаги воспроизведения и пример ожидаемого результата",
        "question": "Подготовить ответ на основе документации репозитория"
    }
    return actions.get(verdict.kind, "Нужна ручная проверка")


def check_patch(issue_number, work, reviewer):
    tests = reviewer.call("run_tests")
    regression = reviewer.call("new_tests_on_original")
    changed = json.loads(reviewer.call("changed_files"))
    paths = sorted(changed if isinstance(changed, (list, dict)) else [])
    patch = reviewer.call("diff")

    new_test = any(re.fullmatch(r"tests/test_[a-z0-9_]+\.py", path) for path in paths)
    code_changed = any(path.endswith(".py") and not path.startswith("tests/") for path in paths)
    regression_ok = exit_code(regression) == 1 and bool(re.search(r"\bFAILED\b|\bfailed\b|AssertionError|\bFAIL:", regression))

    if any(error in regression for error in ("ImportError", "ModuleNotFoundError", "ERROR collecting")):
        regression_ok = False

    matches = sorted((ROOT / "benchmarks" / "acceptance").glob(f"test_issue_{issue_number:02d}*.py"))
    acceptance_ok = None

    if len(matches) == 1:
        command = [
            "docker", "run", "--rm", "--network", "none", "--memory", "1g", "--cpus", "1",
            "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--tmpfs", "/tmp:rw,size=128m",
            "--mount", f"type=bind,source={Path(work) / 'repo'},target=/work/repo,readonly",
            "--mount", f"type=bind,source={matches[0].parent.resolve()},target=/work/acceptance,readonly",
            "--workdir", "/work/repo", "-e", "PYTHONPATH=/work/repo",
            "--entrypoint", "python", SANDBOX_IMAGE,
            "-m", "pytest", "-q", "-p", "no:cacheprovider", f"/work/acceptance/{matches[0].name}"
        ]
        process = subprocess.run(command, capture_output=True, text=True, timeout=180)
        acceptance_ok = process.returncode == 0

    checks = {
        "tests_passed": exit_code(tests) == 0,
        "regression_detected": regression_ok,
        "acceptance_passed": acceptance_ok,
        "new_test_added": new_test,
        "code_changed": code_changed,
        "changed_files": paths
    }
    checks["ready_for_review"] = all([ checks["tests_passed"], regression_ok, new_test, code_changed, acceptance_ok is True])
    return checks, patch


def process_issue(issue, all_issues, readme, repo_path, llm):
    runner = AgentRunner(llm)
    call_start = len(llm.calls)
    started = time.perf_counter()
    run_id = f"{issue['number']:02d}-{uuid4().hex[:8]}"
    verdict = runner.triage(issue, all_issues, readme, "haiku", f"run/{run_id}/triage")
    result = { "issue": issue["number"], "kind": verdict.kind, "reason": verdict.reason, "duplicate_of": verdict.duplicate_of, "status": "requires_human_review", "tools_used": []}

    if verdict.kind != "bug":
        result["proposed_action"] = action_for(verdict)
    else:
        box, work, _ = open_sandbox(repo_path)

        try:
            coder = RoleTools(box, CODER_TOOLS)
            reviewer = RoleTools(box, REVIEWER_TOOLS)
            output = runner.fix_bug(issue, verdict.plan, coder, "sonnet", f"run/{run_id}/coder")
            checks, patch = check_patch(issue["number"], work, reviewer)
            result["checks"] = checks
            result["tools_used"] = [  call["function"]["name"] for message in output["messages"] for call in (message.get("tool_calls") or [])]

            if checks["ready_for_review"]:
                decision = runner.review(issue, patch, checks, "mini", f"run/{run_id}/review")
                result["review"] = decision.model_dump()
                result["status"] = "ready_for_human_approval" if decision.approved else "review_rejected"
            else:
                result["status"] = "checks_failed"

            if patch and patch != "no changes":
                patch_path = ROOT / "logs" / f"run_{run_id}.patch"
                patch_path.parent.mkdir(exist_ok=True)
                patch_path.write_text(patch, encoding="utf-8")
                result["patch_file"] = str(patch_path)

        finally:
            box.close()
            shutil.rmtree(work, ignore_errors=True)

    calls = llm.calls[call_start:]
    result["usage"] = {
        "calls": len(calls),
        "tokens_in": sum(c["prompt"] for c in calls),
        "tokens_out": sum(c["completion"] for c in calls),
        "cost_usd": round(sum(c["cost"] for c in calls), 6),
        "seconds": round(time.perf_counter() - started, 2)
    }

    output_path = ROOT / "logs" / f"run_{run_id}.json"
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Результат сохранён:", output_path)
    print("Статус:", result["status"], "| публикации в GitHub не было")
    return result
