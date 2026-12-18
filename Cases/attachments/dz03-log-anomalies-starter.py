"""ДЗ 3. Частоты, всплески и составные сигнатуры в журнале «Астры»."""

from __future__ import annotations

import argparse
import csv
import json
import random
import runpy
import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABS = ROOT / "M4-search-and-hashing/attachments"
lab8 = runpy.run_path(str(LABS / "lab08-hash-table-starter.py"))
kmp_search = runpy.run_path(str(LABS / "lab07-substring-search-starter.py"))[
    "kmp_search"
]
# Из генератора берём только опубликованные правила, без позиций в журнале.
SIGNATURES = runpy.run_path(str(ROOT / "scripts/generate_data.py"))["SIGNATURES"]
EVENTS = ("login", "net_conn", "exec")
WINDOW = 10.0
Record = tuple[float, str, str, str]
EventKey = tuple[str, str]


def pair_hash(key: EventKey, capacity: int) -> int:
    process, kind = key
    return lab8["poly_hash"](process + "\0" + kind, capacity)


class HashTable(lab8["HashTable"]):
    """Цепочки и удвоение при загрузке выше 0,75 унаследованы из ЛР 8."""

    def __init__(self, capacity: int = 8):
        super().__init__(capacity=capacity, hash_fn=pair_hash)

    def items(self) -> list[tuple[EventKey, int]]:
        return [pair for bucket in self._buckets for pair in bucket]


def parse_log(path: str | Path) -> list[Record]:
    """Время — секунды с начала суток первой записи или числовое поле CSV."""
    result = []
    midnight = None
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, delimiter=";")
        for i, (stamp, proc, kind, details) in enumerate(rows):
            if i == 0 and stamp == "timestamp":
                continue
            try:
                t = float(stamp)
            except ValueError:
                moment = datetime.fromisoformat(stamp)
                if midnight is None:
                    midnight = moment.replace(hour=0, minute=0, second=0, microsecond=0)
                t = (moment - midnight).total_seconds()
            if result and t < result[-1][0]:
                raise ValueError(f"Время уменьшилось на строке {i + 1}")
            result.append((t, proc, kind, details))
    return result


def event_frequencies(records: list[Record]) -> HashTable:
    table = HashTable()
    for _, proc, kind, _ in records:
        key = (proc, kind)
        table.put(key, table.get(key, 0) + 1)
    return table


def burst_windows(
    records: list[Record], event_type: str, window: float, threshold: int
) -> list[tuple[float, float, int]]:
    """Окно [t, t + window) для каждого события, включая одинаковые метки."""
    times = [t for t, _, kind, _ in records if kind == event_type]
    left = right = 0
    windows = []
    for t in times:
        while times[left] < t:
            left += 1
        while right < len(times) and times[right] < t + window:
            right += 1
        if right - left > threshold:
            windows.append((t, t + window, right - left))
    return windows


def burst_lines(records, event_type, windows):
    """Объединение перекрывающихся окон за один проход по времени."""
    lines = set()
    current = 0
    for i, (t, _, kind, _) in enumerate(records):
        if kind != event_type:
            continue
        while current < len(windows) and windows[current][1] <= t:
            current += 1
        if current == len(windows):
            break
        if windows[current][0] <= t:
            lines.add(i)
    return lines


def find_all(text: str, pattern: str) -> list[int]:
    """КМП из ЛР 7 сохраняет перекрывающиеся вхождения."""
    return kmp_search(text, pattern)[0]


def find_signatures(
    records: list[Record], signatures: list[str]
) -> list[tuple[int, str, int]]:
    return [
        (i, sig, pos)
        for i, (_, _, _, text) in enumerate(records)
        for sig in signatures
        for pos in find_all(text, sig)
    ]


def sequences(records: list[Record]):
    """Правило требует совпадения всех соседних шагов у одного процесса."""
    matches = []
    for rule in SIGNATURES:
        steps = rule["steps"]
        for i in range(len(records) - len(steps) + 1):
            if records[i][2] != steps[0][0]:
                continue
            hits = []
            for offset, (kind, pattern) in enumerate(steps):
                _, proc, event, details = records[i + offset]
                if proc != records[i][1] or event != kind:
                    break
                positions = find_all(details, pattern)
                if not positions:
                    break
                hits.extend((i + offset, pattern, pos) for pos in positions)
            else:
                matches.append((rule["name"], hits))
    return matches


def load_answer_positions(path: str | Path) -> set[int]:
    answers = json.loads(Path(path).read_text(encoding="utf-8"))
    lines = {
        i
        for b in answers["bursts"]
        for i in range(b["start_index"], b["end_index"] + 1)
    }
    for sig in answers["signatures"]:
        lines.update(sig["indices"])
    return lines


def detector_metrics(
    found_lines: set[int], answer_lines: set[int]
) -> tuple[float, float]:
    tp = len(found_lines & answer_lines)
    return (
        tp / len(found_lines) if found_lines else 0.0,
        tp / len(answer_lines) if answer_lines else 0.0,
    )


def _naive_substring_positions(text: str, pattern: str) -> list[int]:
    """Эталон для поиска сигнатур: все вхождения через str.find (с перекрытиями)."""
    positions: list[int] = []
    start = 0
    while True:
        i = text.find(pattern, start)
        if i == -1:
            return positions
        positions.append(i)
        start = i + 1


def _naive_burst_windows(
    records: list[Record], event_type: str, window: float, threshold: int
) -> list[tuple[float, float, int]]:
    """Наивный эталон окон: двойной цикл O(k²) — только для сверки на малых данных."""
    times = [t for (t, _p, e, _d) in records if e == event_type]
    result: list[tuple[float, float, int]] = []
    for t0 in times:
        cnt = sum(1 for t in times if t0 <= t < t0 + window)
        if cnt > threshold:
            result.append((t0, t0 + window, cnt))
    return result


# ---------------------------------------------------------------------------
# 4. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def self_check() -> None:
    """Граничные и типовые случаи + сверка с эталонами из стандартной библиотеки."""
    # --- хеш-таблица: граничные случаи и сверка с dict ---
    ht = HashTable()
    assert ht.get(("sshd", "AUTH_FAIL")) is None  # отсутствующий ключ
    ht.put(("sshd", "AUTH_FAIL"), 1)
    ht.put(("sshd", "AUTH_FAIL"), 2)  # обновление, а не дубль
    assert ht.get(("sshd", "AUTH_FAIL")) == 2
    assert len(ht.items()) == 1
    rng = random.Random(0)
    reference: dict = {}
    ht2 = HashTable()
    for _ in range(500):  # сверка с эталоном dict
        key = (f"proc{rng.randint(0, 9)}", f"ev{rng.randint(0, 4)}")
        value = rng.randint(0, 100)
        reference[key] = value
        ht2.put(key, value)
    assert sorted(ht2.items()) == sorted(reference.items())

    # --- частоты: пустой журнал и сверка с collections.Counter ---
    assert event_frequencies([]).items() == []
    demo: list[Record] = [
        (0.0, "init", "START", "boot sequence"),
        (1.5, "sshd", "AUTH_FAIL", "invalid password for root"),
        (2.0, "sshd", "AUTH_FAIL", "invalid password for admin"),
        (3.2, "cron", "EXEC", "job=backup"),
    ]
    ref = Counter((p, e) for (_t, p, e, _d) in demo)
    assert sorted(event_frequencies(demo).items()) == sorted(ref.items())

    # --- скользящее окно: граничные случаи и сверка с наивным эталоном ---
    assert burst_windows([], "AUTH_FAIL", WINDOW, 3) == []
    burst = [(float(i), "sshd", "AUTH_FAIL", "x") for i in range(6)]  # всплеск
    quiet = [(100.0 + 20.0 * i, "sshd", "AUTH_FAIL", "x") for i in range(4)]  # редкие
    events = burst + quiet
    assert burst_windows(events, "AUTH_FAIL", WINDOW, 4) == _naive_burst_windows(
        events, "AUTH_FAIL", WINDOW, 4
    )
    assert burst_windows(quiet, "AUTH_FAIL", WINDOW, 1) == []  # не всплеск

    # --- поиск сигнатур: перекрытия, отсутствие вхождений, сверка с str.find ---
    text = "abababa segfault at 0xdead segfault"
    for pattern in ("aba", "segfault", "нет такой строки", "a"):
        assert find_all(text, pattern) == _naive_substring_positions(text, pattern)
    rec: list[Record] = [(0.0, "kernel", "MSG", text)]
    assert [(0, "segfault", 8), (0, "segfault", 27)] == find_signatures(
        rec, ["segfault"]
    )

    # --- метрики детектора: типовой случай и пустые множества ---
    precision, recall = detector_metrics({1, 2, 3}, {2, 3, 4})
    assert abs(precision - 2 / 3) < 1e-9 and abs(recall - 2 / 3) < 1e-9
    assert detector_metrics(set(), {1}) == (0.0, 0.0)  # детектор ничего не нашёл
    lab8["check_invariants"](ht2)
    for _ in range(200):
        times = sorted(rng.randrange(30) for _ in range(40))
        rows = [(t, "p", rng.choice("ab"), "x") for t in times]
        expect = _naive_burst_windows(rows, "a", WINDOW, 5)
        assert burst_windows(rows, "a", WINDOW, 5) == expect
        assert burst_lines(rows, "a", expect) == {
            i
            for i, (t, _, e, _) in enumerate(rows)
            if e == "a" and any(l <= t < r for l, r, _ in expect)
        }
        word = "".join(rng.choices("ab", k=40))
        pattern = "".join(rng.choices("ab", k=3))
        assert find_all(word, pattern) == _naive_substring_positions(word, pattern)
    for rule in SIGNATURES:
        rows = [
            (float(i), "p", event, text)
            for i, (event, text) in enumerate(rule["steps"])
        ]
        assert sequences(rows) == [
            (rule["name"], [(i, row[3], 0) for i, row in enumerate(rows)])
        ]
        assert sequences(rows[:-1]) == []
        rows[0] = (0, "другой", *rows[0][2:])
        assert sequences(rows) == []
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 5. Бенчмарк этапов детектора (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

REPEATS = 5


def bench(fn, *args) -> float:
    """Медиана времени выполнения fn(*args) по REPEATS запускам, с прогревом."""
    fn(*args)  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def scan_windows(records, events, threshold):
    return [(kind, burst_windows(records, kind, WINDOW, threshold)) for kind in events]


def run_benchmarks(records, events, threshold, out):
    import matplotlib.pyplot as plt

    sizes = [n for n in (1000, 3000, 10000, 30000) if n < len(records)] + [len(records)]
    rows = []
    print("n, частоты / окна / сигнатуры (мс)")
    for n in sizes:
        prefix = records[:n]
        times = (
            bench(event_frequencies, prefix),
            bench(scan_windows, prefix, events, threshold),
            bench(sequences, prefix),
        )
        rows.append(times)
        print(n, *(round(t * 1000, 3) for t in times))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for j, label in enumerate(("Частоты", "Окна 10 с", "Сигнатуры")):
        ax.loglog(sizes, [row[j] * 1000 for row in rows], "o-", label=label)
    ax.set(
        title="Время обработки журнала по этапам",
        xlabel="Количество записей",
        ylabel="Медиана времени, мс",
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "dz03_timings.png", dpi=150)
    plt.close(fig)


def detect(records, events, threshold, out):
    counts = event_frequencies(records)
    lab8["check_invariants"](counts)
    ref = Counter((p, e) for _, p, e, _ in records)
    assert sorted(counts.items()) == sorted(ref.items())
    print(
        f"Пар процесс/событие: {len(counts)}. Чаще всего:",
        max(counts.items(), key=lambda p: p[1]),
    )
    found = set()
    with (out / "dz03_windows.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["event_type", "start_s", "end_s", "events", "multiplicity"])
        for event, windows in scan_windows(records, events, threshold):
            lines = burst_lines(records, event, windows)
            found.update(lines)
            print(event, "окон:", len(windows), "строк:", len(lines))
            for window, count in Counter(windows).items():
                writer.writerow([event, *window, count])
            # Печатаем смежные диапазоны номеров строк для сверки с отчётом.
            for i in sorted(lines):
                if i - 1 not in lines:
                    print("  начало", i, records[i][:3])
                if i + 1 not in lines:
                    print("  конец", i, records[i][:3])
    for name, hits in sequences(records):
        print(name, [(i, pos) for i, _, pos in hits], records[hits[0][0]][1])
        found.update(i for i, _, _ in hits)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "data/generated")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent)
    ap.add_argument("--log", type=Path)
    ap.add_argument("--answers", type=Path, help="только для итоговой сверки")
    ap.add_argument("--events", nargs="+", default=EVENTS)
    ap.add_argument("--threshold", type=int, default=10)
    args = ap.parse_args()
    self_check()
    path = args.log or args.data / "logs_events.csv"
    manifest = path.with_name("manifest.json")
    if manifest.exists():
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if info["variant"] != args.variant or "logs" not in info["sets"]:
            ap.error("Проверьте вариант и наличие набора logs в manifest.json")
    records = parse_log(path)
    if not records:
        ap.error("Пустой журнал")
    args.out.mkdir(parents=True, exist_ok=True)
    found = detect(records, args.events, args.threshold, args.out)
    run_benchmarks(records, args.events, args.threshold, args.out)
    if args.answers:
        expected = load_answer_positions(args.answers)
        precision, recall = detector_metrics(found, expected)
        print(
            f"TP={len(found & expected)}, FP={len(found - expected)}, FN={len(expected - found)}"
        )
        print(f"precision={precision:.5f}, recall={recall:.5f}")
        print("Ложные срабатывания:", sorted(found - expected))
        print("Пропуски:", sorted(expected - found))


if __name__ == "__main__":
    main()
