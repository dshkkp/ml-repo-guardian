import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "logs" / "full-v2_summary.csv"

COLUMNS = [
    "Конфигурация",
    "Triage",
    "Баги",
    "Стоимость, $",
    "Цена исправления, центы",
    "LLM/задачу",
    "Tools/задачу",
    "Входные токены",
    "Выходные токены",
    "Время, с",
]

EXPECTED = {
    "all_mini", "all_haiku", "all_sonnet",
    "team", "team_no_reviewer", "single_sonnet",
}


def main():
    if not SUMMARY.is_file():
        raise FileNotFoundError(f"Файл не найден: {SUMMARY}")

    with SUMMARY.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        rows = list(reader)

    if len(header) != len(COLUMNS):
        raise ValueError("Неверное количество столбцов")

    if {row[0] for row in rows} != EXPECTED:
        raise ValueError("Набор конфигураций не совпадает с ожидаемым")

    if any(len(row) != len(COLUMNS) for row in rows):
        raise ValueError("Некорректная строка в CSV")

    print("| " + " | ".join(COLUMNS) + " |")
    print("| " + " | ".join(["---"] * len(COLUMNS)) + " |")

    for row in rows:
        print("| " + " | ".join(row) + " |")

    total = sum(float(row[3]) for row in rows)

    print("\nКонфигураций:", len(rows))
    print("Экспериментальных прогонов: 60")
    print(f"Общая стоимость: ${total:.4f}")


if __name__ == "__main__":
    main()
