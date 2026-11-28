
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run(*command):
    print("\n>", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    if not shutil.which("docker"):
        raise RuntimeError("Docker не найден. Установите Docker Desktop.")

    if not shutil.which("git"):
        raise RuntimeError("Git не найден.")

    if not (ROOT / ".env").is_file():
        raise RuntimeError("Создайте .env по образцу .env.example")

    run(sys.executable, "-m", "pip", "install", "-r", "requirements.txt")

    from dotenv import dotenv_values
    env = dotenv_values(ROOT / ".env")
    required = ("GITHUB_REPO", "GITHUB_TOKEN", "OPENROUTER_API_KEY")
    missing = [key for key in required if not env.get(key)]

    if missing:
        raise RuntimeError( "Не заполнены переменные .env: " + ", ".join(missing))

    repo = env["GITHUB_REPO"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("GITHUB_REPO должен иметь формат owner/name")

    target = ROOT.parent / "ml-pipeline-lab"

    if not target.exists():
        print("\nКлонируем целевой репозиторий...")
        run( "git", "clone", "--depth", "1", f"https://github.com/{repo}.git", str(target))
    elif not (target / "README.md").is_file():
        raise RuntimeError(f"Проверьте содержимое папки: {target}")

    run("docker", "compose", "--profile", "build-only", "build", "sandbox-image")
    run("docker", "compose", "up", "-d", "github-mcp")
    run(sys.executable, "-m", "guardian", *sys.argv[1:])


if __name__ == "__main__":
    main()
