"""Human-approved, draft-only GitHub publishing for ML Repo Guardian.

Default: local preview, no network or credentials.
Publishing: explicit --apply + interactive confirmation.

Usage:
    python -m guardian.publish logs/run_03-96f7a9e6.json
    python -m guardian.publish logs/run_03-96f7a9e6.json --apply
"""

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .config import ROOT

EXPECTED_REPO = "dshkkp/ml-pipeline-lab"
BASE_BRANCH = "main"
SAFE_SOURCE = {"dataset.py", "metrics.py", "model_io.py", "pipeline.py", "README.md"}
SECRET_PATTERN = re.compile(
    r"(?:sk-or-v1-[A-Za-z0-9_-]{10,}|github_pat_[A-Za-z0-9_]{10,}|"
    r"ghp_[A-Za-z0-9]{10,}|(?:OPENROUTER_API_KEY|GITHUB_WRITE_TOKEN|"
    r"GITHUB_TOKEN)\s*=\s*['\"]?[^\s'\"]{12,})",
    re.IGNORECASE,
)


def _allowed_path(path: str, issue: int) -> bool:
    if path.startswith("/") or "\\" in path or ".." in path.split("/"):
        return False
    return path in SAFE_SOURCE or path in {
        f"tests/test_issue_{issue}.py", f"tests/test_issue_{issue:02d}.py"
    }


def _patch_paths(patch: str) -> list[str]:
    """Accept only standard unified file headers with matching a/ and b/ paths."""
    before, after = [], []
    for line in patch.splitlines():
        if line.startswith("--- "):
            before.append(line[4:].strip())
        if line.startswith("+++ "):
            after.append(line[4:].strip())
    if not before or len(before) != len(after):
        raise ValueError("В патче отсутствуют корректные парные заголовки файлов")
    paths = []
    for old, new in zip(before, after):
        if not old.startswith("a/") or not new.startswith("b/") or old[2:] != new[2:]:
            raise ValueError(f"Неожиданные пути в патче: {old}, {new}")
        paths.append(new[2:])
    if len(set(paths)) != len(paths):
        raise ValueError("В патче повторяются пути файлов")
    return paths


def _load_run(run_file: Path) -> tuple[dict, str, list[str], str]:
    run_file = run_file.resolve()
    run = json.loads(run_file.read_text(encoding="utf-8"))
    issue = run.get("issue")
    if not isinstance(issue, int) or issue < 1:
        raise ValueError("В журнале отсутствует корректный номер Issue")
    match = re.fullmatch(rf"run_{issue:02d}-([0-9a-f]{{8}})\.json", run_file.name)
    if not match:
        raise ValueError("Ожидается имя журнала вида run_03-96f7a9e6.json")
    branch = f"fix/issue-{issue}-{match.group(1)}"

    checks = run.get("checks") or {}
    required = ("tests_passed", "regression_detected", "acceptance_passed",
                "new_test_added", "code_changed", "ready_for_review")
    if run.get("status") != "ready_for_human_approval" or not run.get("review", {}).get("approved"):
        raise ValueError("Исправление не одобрено для человеческой проверки")
    if not all(checks.get(key) is True for key in required):
        raise ValueError("Не пройдены все обязательные проверки исправления")

    # Always derive the patch filename from the local run JSON. A logged Windows
    # absolute path is intentionally not used as a trusted path.
    patch_path = run_file.with_suffix(".patch")
    patch = patch_path.read_text(encoding="utf-8")
    paths = _patch_paths(patch)
    if set(paths) != set(checks.get("changed_files") or []):
        raise ValueError("Список файлов патча не совпадает с журналом проверок")
    if not all(_allowed_path(path, issue) for path in paths):
        raise ValueError("Патч содержит файлы вне белого списка")
    if not any(path in SAFE_SOURCE for path in paths):
        raise ValueError("В патче нет изменений исходного кода")
    if not any(path.startswith("tests/test_issue_") for path in paths):
        raise ValueError("В патче отсутствует регрессионный тест")
    if SECRET_PATTERN.search(patch):
        raise ValueError("Патч содержит строку, похожую на секрет")
    if "\x00" in patch:
        raise ValueError("Бинарные патчи запрещены")
    return run, patch, paths, branch


def _apply_in_temporary_copy(repo_path: Path, patch: str, paths: list[str]) -> tuple[dict, dict]:
    """Return (old, new) bytes; never mutate the original local repository."""
    repo_path = repo_path.resolve()
    if not repo_path.is_dir():
        raise FileNotFoundError(f"Локальный целевой репозиторий не найден: {repo_path}")
    if shutil.which("git") is None:
        raise RuntimeError("Для проверки патча необходим Git в PATH")

    old = {path: (repo_path / path).read_bytes() if (repo_path / path).exists() else None
           for path in paths}
    for path in paths:
        if path.startswith("tests/") and old[path] is not None:
            raise ValueError(f"Регрессионный тест уже существует: {path}")

    with tempfile.TemporaryDirectory(prefix="mlrg-publish-") as temp:
        working = Path(temp) / "repo"
        shutil.copytree(repo_path, working, ignore=shutil.ignore_patterns(
            ".git", ".env", ".env.*", ".venv", "__pycache__", ".pytest_cache", "logs"
        ))
        patch_file = Path(temp) / "candidate.patch"
        patch_file.write_text(patch, encoding="utf-8")
        for extra in (["--check"], []):
            process = subprocess.run(
                ["git", "apply", *extra, str(patch_file)], cwd=working,
                capture_output=True, text=True, timeout=30, check=False
            )
            if process.returncode:
                raise ValueError(f"Патч не применяется к исходному репозиторию: {process.stderr.strip()[:500]}")
        new = {}
        for path in paths:
            file = working / path
            if not file.is_file():
                raise ValueError(f"После патча отсутствует файл: {path}")
            new[path] = file.read_bytes()
            if SECRET_PATTERN.search(new[path].decode("utf-8", errors="replace")):
                raise ValueError(f"В итоговом файле обнаружен возможный секрет: {path}")
            if new[path] == old[path]:
                raise ValueError(f"Патч не изменил файл: {path}")
        return old, new


class GitHubAPI:
    def __init__(self, token: str):
        import httpx
        self.client = httpx.Client(
            base_url=f"https://api.github.com/repos/{EXPECTED_REPO}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=30,
        )

    def call(self, method: str, path: str, *, missing_ok=False, **kwargs):
        response = self.client.request(method, path, **kwargs)
        if missing_ok and response.status_code == 404:
            return None
        if response.status_code >= 400:
            raise RuntimeError(f"GitHub HTTP {response.status_code}: {response.text[:400]}")
        return response.json() if response.content else None

    def close(self):
        self.client.close()


def _publish(run: dict, branch: str, old: dict, new: dict) -> str:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    if os.getenv("GITHUB_REPO") != EXPECTED_REPO:
        raise ValueError(f"GITHUB_REPO должен быть равен {EXPECTED_REPO}")
    token = os.getenv("GITHUB_WRITE_TOKEN", "")
    if not token:
        raise ValueError("В .env отсутствует GITHUB_WRITE_TOKEN (Contents + Pull requests: Write)")

    api = GitHubAPI(token)
    try:
        # Read current main head and ensure the patch was created for its content.
        base_sha = api.call("GET", f"/git/ref/heads/{BASE_BRANCH}")["object"]["sha"]
        base_commit = api.call("GET", f"/git/commits/{base_sha}")
        base_tree = base_commit["tree"]["sha"]
        for path, before in old.items():
            remote = api.call("GET", f"/contents/{path}", params={"ref": base_sha}, missing_ok=True)
            if remote is None:
                remote_bytes = None
            else:
                if remote.get("type") != "file" or remote.get("encoding") != "base64":
                    raise RuntimeError(f"Не удалось проверить исходную версию {path} в GitHub")
                remote_bytes = base64.b64decode(remote["content"])
            if remote_bytes != before:
                raise RuntimeError(f"Файл {path} в GitHub отличается от локальной базы. Публикация отменена")

        # All checks are done; create a single atomic commit on a new branch.
        tree_items = []
        for path, content in new.items():
            blob = api.call("POST", "/git/blobs", json={
                "content": base64.b64encode(content).decode("ascii"), "encoding": "base64"
            })
            tree_items.append({"path": path, "mode": "100644", "type": "blob", "sha": blob["sha"]})

        tree = api.call("POST", "/git/trees", json={"base_tree": base_tree, "tree": tree_items})
        issue = run["issue"]
        commit = api.call("POST", "/git/commits", json={
            "message": f"fix: resolve issue #{issue}", "tree": tree["sha"], "parents": [base_sha]
        })
        api.call("POST", "/git/refs", json={"ref": f"refs/heads/{branch}", "sha": commit["sha"]})

        summary = (run.get("review") or {}).get("summary", "Automated patch reviewed locally.")
        pr = api.call("POST", "/pulls", json={
            "title": f"fix: resolve issue #{issue}", "head": branch, "base": BASE_BRANCH,
            "draft": True,
            "body": f"Closes #{issue}\n\n{summary}\n\nAutomated tests passed. Human review required before merge."
        })
        return pr["html_url"]
    finally:
        api.close()


def main():
    parser = argparse.ArgumentParser(description="Preview or human-approve a draft PR for an agent patch")
    parser.add_argument("run_json", type=Path, help="logs/run_XX-XXXXXXXX.json")
    parser.add_argument("--repo-path", type=Path, default=ROOT.parent / "ml-pipeline-lab")
    parser.add_argument("--apply", action="store_true", help="Publish only after a typed confirmation")
    args = parser.parse_args()

    run, patch, paths, branch = _load_run(args.run_json)
    old, new = _apply_in_temporary_copy(args.repo_path, patch, paths)
    issue = run["issue"]
    print(f"\nРепозиторий: {EXPECTED_REPO}")
    print(f"Основа: {BASE_BRANCH}")
    print(f"Ветка: {branch}")
    print("Файлы: " + ", ".join(paths))
    print("Pull Request: черновик (draft)")
    print("Автоматическое слияние: запрещено")
    print("\nПОЛНЫЙ ПАТЧ:\n" + patch)
    if not args.apply:
        print("\nРежим предварительного просмотра. В GitHub ничего не записано.")
        return

    phrase = f"подтверждаю публикацию #{issue}"
    print(f"\nЧтобы создать ветку и черновик PR, введи точно: {phrase}")
    if input("> ").strip() != phrase:
        print("Публикация отменена. GitHub не изменён.")
        return

    url = _publish(run, branch, old, new)
    print(f"\nСоздан черновик Pull Request: {url}")


if __name__ == "__main__":
    main()
