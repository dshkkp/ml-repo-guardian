
import hashlib
import json
import shutil
from pathlib import Path

from guardian.mcp_client import (
    open_sandbox,
    CODER_TOOLS,
    REVIEWER_TOOLS,
)

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "ml-pipeline-lab"
OUTPUT = ROOT / "sandbox_pins.json"


def fingerprint(tool):
    data = {
        "name": tool.name,
        "description": tool.description or "",
        "input_schema": tool.input_schema,
    }

    canonical = json.dumps(
        data,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            "sandbox_pins.json уже существует. "
            "Не перезаписываем закреплённые отпечатки."
        )

    box, work, name = open_sandbox(SOURCE)

    try:
        actual = {tool.name for tool in box.tools}
        expected = CODER_TOOLS | REVIEWER_TOOLS | {"run_acceptance"}

        if actual != expected:
            raise RuntimeError(
                f"Набор инструментов изменился: {actual ^ expected}"
            )

        pins = {
            tool.name: fingerprint(tool)
            for tool in box.tools
        }

        OUTPUT.write_text(
            json.dumps(pins, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print("Файл создан:", OUTPUT)
        print("Количество инструментов:", len(pins))
        print("Названия:", ", ".join(sorted(pins)))

    finally:
        box.close()
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
