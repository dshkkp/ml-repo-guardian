
import argparse
from pathlib import Path

from .config import ROOT, load_settings
from .github import GitHubMCP, open_issues
from .llm import LLMClient
from .workflow import process_issue


def main():
    parser = argparse.ArgumentParser( description="ML Repo Guardian — AI-агент для GitHub Issues")
    parser.add_argument( "--issue", type=int, help="Номер GitHub Issue для обработки")
    parser.add_argument( "--run", action="store_true", help="Запустить агентов с платными вызовами OpenRouter")
    parser.add_argument( "--repo-path", type=Path, default=ROOT.parent / "ml-pipeline-lab", help="Локальный путь к целевому репозиторию")
    args = parser.parse_args()

    if args.run and args.issue is None:
        parser.error("Для --run необходимо указать --issue")

    settings = load_settings()
    print(f"GitHub: {settings.github_repo}")
    print("Подключаю GitHub MCP...")
    gh = GitHubMCP(settings.github_token)
    try:
        issues = open_issues(gh, settings.github_repo)
    finally:
        gh.close()

    print(f"Загружено открытых Issues: {len(issues)}")

    if args.issue is None:
        for issue in issues:
            print(f"  #{issue['number']} — {issue['title']}")
        print("\nДля просмотра задачи: python -m guardian --issue 1")
        return

    issue = next( (item for item in issues if item["number"] == args.issue), None)
    if issue is None:
        parser.error(f"Issue #{args.issue} не найдена среди открытых задач")

    print(f"\nIssue #{issue['number']}: {issue['title']}")
    print(f"\nОписание:\n{issue['body']}")

    if not args.run:
        print("\nРежим просмотра. Агенты не запускались.")
        print(f"Для обработки: python -m guardian --issue {args.issue} --run")
        return

    repo_path = args.repo_path.expanduser().resolve()

    if not repo_path.is_dir():
        parser.error(f"Репозиторий не найден: {repo_path}")

    readme_path = repo_path / "README.md"
    if not readme_path.is_file():
        parser.error(f"Не найден README.md: {readme_path}")

    readme = readme_path.read_text(encoding="utf-8")

    client = LLMClient(settings)
    try:
        result = process_issue( issue=issue, all_issues=issues, readme=readme, repo_path=repo_path, llm=client)
        print(f"\nИтог: {result['status']}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
