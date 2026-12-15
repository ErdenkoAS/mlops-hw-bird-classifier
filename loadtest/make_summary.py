"""Собирает результаты прогона в одну таблицу: loadtest/results/summary.md."""
import csv
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results"
MEM_UNITS = {"KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0, "kB": 1 / 1000, "MB": 1.0, "GB": 1000.0, "B": 1e-6}


def load_stages() -> dict:
    stages = {}
    for name, users, kind, stamp in csv.reader((OUT / "stages.csv").open(), delimiter=";"):
        stages.setdefault(name, {"users": int(users)})[kind] = int(stamp)
    return stages


def load_resources() -> list:
    samples = []
    for row in csv.reader((OUT / "stats.csv").open(), delimiter=";"):
        if len(row) != 3:
            continue
        stamp, cpu, memory = row
        match = re.match(r"([\d.]+)\s*([A-Za-z]+)", memory)
        if not match:
            continue
        samples.append((int(stamp), float(cpu.rstrip("%")), float(match.group(1)) * MEM_UNITS.get(match.group(2), 1.0)))
    return samples


def main() -> None:
    stages, resources = load_stages(), load_resources()
    header = ("| Ступень | Клиентов | Запросов | Ошибок | Запросов/с | Медиана, мс | p95, мс | p99, мс | Макс., мс "
              "| CPU средн., % | CPU макс., % | Память макс., МБ |")
    lines = [header, "|" + "---|" * 12]
    for name, stage in sorted(stages.items(), key=lambda item: item[1]["start"]):
        stats_file = OUT / f"{name}_stats.csv"
        if not stats_file.exists() or "end" not in stage:
            continue
        row = next(r for r in csv.DictReader(stats_file.open()) if r["Name"] == "Aggregated")
        window = [(cpu, mem) for stamp, cpu, mem in resources if stage["start"] + 5 <= stamp <= stage["end"]]
        cpu_avg = f"{sum(c for c, _ in window) / len(window):.0f}" if window else "—"
        cpu_max = f"{max(c for c, _ in window):.0f}" if window else "—"
        mem_max = f"{max(m for _, m in window):.0f}" if window else "—"
        lines.append(
            f"| {name} | {stage['users']} | {row['Request Count']} | {row['Failure Count']} "
            f"| {float(row['Requests/s']):.2f} | {float(row['50%']):.0f} | {float(row['95%']):.0f} "
            f"| {float(row['99%']):.0f} | {float(row['Max Response Time']):.0f} "
            f"| {cpu_avg} | {cpu_max} | {mem_max} |"
        )
    text = "\n".join(lines) + "\n"
    (OUT / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
