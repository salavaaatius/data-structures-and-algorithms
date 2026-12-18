"""ДЗ 1. Проверка двух версий QuickSort на одинаковых входах."""

from __future__ import annotations

import argparse
import importlib.util
import random
import statistics
import time
from collections import Counter
from pathlib import Path

AI_CODE_PATH = Path(__file__).with_name("dz01-ai-code.py")
SIZES = (100, 200, 400, 800, 1600, 3200, 6400)
REPEATS = 5


def load_quicksort(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.quicksort


def is_sorted(a: list[int]) -> bool:
    return all(a[i - 1] <= a[i] for i in range(1, len(a)))


def same_multiset(a: list[int], b: list[int]) -> bool:
    return Counter(a) == Counter(b)


def check_invariants(original: list[int], result: list[int]) -> list[str]:
    errors = []
    if not is_sorted(result):
        errors.append("нарушен порядок")
    if not same_multiset(original, result):
        errors.append("изменились кратности")
    return errors


def representative_cases(rng: random.Random) -> list[tuple[str, list[int]]]:
    return [
        ("пустой", []),
        ("один", [7]),
        ("два", [2, -1]),
        ("два одинаковых", [1, 1]),
        ("все одинаковы", [5] * 8),
        ("возрастание", list(range(10))),
        ("убывание", list(range(10, 0, -1))),
        ("смешанный", [-2, 0, 3, -2, 3]),
        ("случайный", [rng.randint(-5, 5) for _ in range(15)]),
    ]


def inspect_sort(fn, data):
    source = data.copy()
    result = fn(source)
    errors = check_invariants(data, result)
    if source != data or result is source:
        errors.append("нарушен контракт копирования")
    if result != sorted(data):
        errors.append("расхождение с sorted")
    return result, errors


def compare_with_reference(fn, rng: random.Random, runs: int = 300) -> int:
    failures = 0
    shortest = None
    for i in range(runs):
        data = [rng.randint(-10, 10) for _ in range(rng.randrange(81))]
        result, errors = inspect_sort(fn, data)
        if errors:
            failures += 1
            if shortest is None or len(data) < len(shortest):
                shortest = data
            print(f"Тест {i + 1}: {data} -> {result}, {errors}")
    print(f"Расхождения: {failures}/{runs}. Кратчайший вход: {shortest}")
    return failures


def bench(fn, data: list[int]) -> float:
    fn(data)
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn(data)
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1000


def verify(label, fn, seed, strict=False):
    rng = random.Random(seed)
    print(f"Версия: {label}, seed={seed}")
    for name, data in representative_cases(rng):
        result, errors = inspect_sort(fn, data)
        print(f"{name}: {data} -> {result}, {errors or 'OK'}")
        if strict and errors:
            raise AssertionError(errors)
    failures = compare_with_reference(fn, rng)
    if strict and failures:
        raise AssertionError("Сортировка не прошла сверку")

    rows = []
    print("n: случайный, по возрастанию, по убыванию (мс)")
    for n in SIZES:
        # Различные ключи изолируют эффект выбора опоры от потери повторов.
        ordered = list(range(n))
        times = []
        for data in (rng.sample(ordered, n), ordered, ordered[::-1]):
            try:
                duration = bench(fn, data)
                if fn(data) != ordered:
                    raise AssertionError("Ошибка на входе бенчмарка")
                times.append(duration)
            except RecursionError:
                if strict:
                    raise
                times.append(None)
        print(n, *("RecursionError" if t is None else f"{t:.4f}" for t in times))
        rows.append((label, n, times))
    return rows


def self_check() -> None:
    """Проверяет вспомогательные функции до основной верификации."""
    assert is_sorted([]) and is_sorted([7]) and is_sorted([1, 2, 2, 3])
    assert not is_sorted([3, 1, 2])
    assert same_multiset([], []) and same_multiset([2, 1, 2], [1, 2, 2])
    assert not same_multiset([1, 1, 2], [1, 2, 2])
    rng = random.Random(0)
    for _ in range(100):  # сверка помощников с эталоном стандартной библиотеки
        a = [rng.randint(-20, 20) for _ in range(rng.randint(0, 30))]
        assert is_sorted(sorted(a))  # эталон sorted() упорядочен
        assert same_multiset(a, sorted(a))  # эталон — перестановка входа
    print("self_check: OK")


def draw(rows, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, version in zip(axes, ("Исходная", "Исправленная")):
        for index, name in enumerate(("Случайный", "По возрастанию", "По убыванию")):
            points = [
                (n, times[index])
                for label, n, times in rows
                if label == version and times[index] is not None
            ]
            if points:
                x, y = zip(*points)
                ax.loglog(x, y, marker="o", label=name)
        ax.set(title=version, xlabel="Размер массива")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
    axes[0].set_ylabel("Медиана времени, мс")
    fig.suptitle(
        "QuickSort на одинаковых массивах · линии обрываются при RecursionError"
    )
    fig.tight_layout()
    fig.savefig(out, dpi=145)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent)
    ap.add_argument("--original-only", action="store_true")
    args = ap.parse_args()
    seed = 30 + args.variant
    self_check()
    rows = verify("Исходная", load_quicksort(AI_CODE_PATH), seed)
    if not args.original_only:
        fixed = AI_CODE_PATH.with_name("dz01-fixed.py")
        rows.extend(verify("Исправленная", load_quicksort(fixed), seed, strict=True))
        args.out.mkdir(parents=True, exist_ok=True)
        draw(rows, args.out / "dz01_sort.png")


if __name__ == "__main__":
    main()
