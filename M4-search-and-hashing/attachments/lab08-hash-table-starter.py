#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 8. Хеш-таблица с отдельным цепочечным хешированием (вариант 7)."""

from __future__ import annotations

import argparse
import random
import statistics
import string
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Хеш-функции для строковых ключей
# ---------------------------------------------------------------------------

P = 31  # основание полинома (простое число, близкое к размеру алфавита)


def poly_hash(key: str, mod: int) -> int:
    """Полиномиальный хеш строки по модулю mod по схеме Горнера.

    h(s) = (s[0]·P^(k-1) + s[1]·P^(k-2) + … + s[k-1]) mod mod.
    Учитывает все символы ключа и их позиции, обеспечивая равномерное
    распределение ключей по бакетам. Сложность: O(|key|).
    """
    h = 0
    for ch in key:
        h = (h * P + ord(ch)) % mod
    return h


def bad_hash(key: str, mod: int) -> int:
    """Заведомо плохая хеш-функция: только первый символ ключа.

    Все ключи с общим первым символом попадают в один бакет — используется
    в эксперименте с гистограммой длин цепочек как контрпример.
    """
    return (ord(key[0]) if key else 0) % mod


# ---------------------------------------------------------------------------
# 2. Хеш-таблица с отдельными цепочками
# ---------------------------------------------------------------------------


class HashTable:
    """Хеш-таблица: бакеты — списки пар (ключ, значение) (отдельные цепочки).

    Инварианты (проверяются в check_invariants):
      1) каждая пара лежит в бакете с индексом hash_fn(ключ, число бакетов);
      2) сумма длин всех цепочек равна len(таблицы);
      3) ключи внутри таблицы не повторяются.
    """

    INITIAL_CAPACITY = 8

    def __init__(
        self,
        capacity: int = INITIAL_CAPACITY,
        hash_fn=poly_hash,
        max_load_factor: float = 0.75,
    ) -> None:
        self._buckets: list[list[tuple[str, object]]] = [[] for _ in range(capacity)]
        self._size = 0
        self._hash_fn = hash_fn
        # max_load_factor=float("inf") отключает rehash — нужно в эксперименте,
        # где коэффициент загрузки задаётся вручную
        self._max_load_factor = max_load_factor

    def _bucket_index(self, key: str) -> int:
        """Индекс бакета для ключа при текущем числе бакетов."""
        return self._hash_fn(key, len(self._buckets))

    @property
    def load_factor(self) -> float:
        """Коэффициент загрузки α = размер / число бакетов."""
        return self._size / len(self._buckets)

    def put(self, key: str, value: object) -> None:
        """Вставить пару или обновить значение существующего ключа.

        После вставки нового ключа при load_factor > max_load_factor
        выполняется _rehash(). Средняя амортизированная сложность: O(1 + α)
        (при поддержании α <= 0.75 — O(1)); худший случай: O(n).
        """
        idx = self._bucket_index(key)
        bucket = self._buckets[idx]
        for i, (k, _v) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self._size += 1
        if self.load_factor > self._max_load_factor:
            self._rehash()

    def get(self, key: str, default: object = None) -> object:
        """Вернуть значение по ключу или default, если ключа нет.

        Средняя сложность: O(1 + α); худший случай: O(n).
        """
        idx = self._bucket_index(key)
        for k, v in self._buckets[idx]:
            if k == key:
                return v
        return default

    def delete(self, key: str) -> None:
        """Удалить ключ; если ключа нет — возбудить KeyError.

        Средняя сложность: O(1 + α); худший случай: O(n).
        """
        idx = self._bucket_index(key)
        bucket = self._buckets[idx]
        for i, (k, _v) in enumerate(bucket):
            if k == key:
                bucket.pop(i)
                self._size -= 1
                return
        raise KeyError(key)

    def __len__(self) -> int:
        return self._size

    def _rehash(self) -> None:
        """Удвоить число бакетов и заново распределить все пары за O(n + m)."""
        old_buckets = self._buckets
        new_capacity = len(old_buckets) * 2
        self._buckets = [[] for _ in range(new_capacity)]
        for bucket in old_buckets:
            for key, value in bucket:
                idx = self._hash_fn(key, new_capacity)
                self._buckets[idx].append((key, value))

    def chain_lengths(self) -> list[int]:
        """Длины всех цепочек — сырьё для гистограммы."""
        return [len(bucket) for bucket in self._buckets]


# ---------------------------------------------------------------------------
# 3. Верификация: инварианты, граничные случаи, сверка с dict
# ---------------------------------------------------------------------------


def check_invariants(table: HashTable) -> None:
    """Программная проверка инвариантов таблицы (см. docstring HashTable)."""
    n_buckets = len(table._buckets)
    seen: set[str] = set()
    for i, bucket in enumerate(table._buckets):
        for key, _value in bucket:
            assert (
                table._hash_fn(key, n_buckets) == i
            ), f"ключ {key!r} лежит не в своём бакете"
            assert key not in seen, f"ключ {key!r} встречается дважды"
            seen.add(key)
    assert sum(table.chain_lengths()) == len(
        table
    ), "сумма длин цепочек не равна размеру таблицы"


def random_keys(rng: random.Random, n: int, length: int = 8) -> list[str]:
    """n различных случайных строковых ключей фиксированной длины."""
    keys: set[str] = set()
    while len(keys) < n:
        keys.add("".join(rng.choice(string.ascii_lowercase) for _ in range(length)))
    return list(keys)


def self_check() -> None:
    """Граничные и типовые случаи + сверка поведения с эталоном dict."""
    t = HashTable()
    assert len(t) == 0
    assert t.get("нет") is None  # отсутствующий ключ -> default
    assert t.get("нет", -1) == -1
    t.put("", 42)  # пустая строка как ключ
    assert t.get("") == 42 and len(t) == 1
    t.delete("")
    assert len(t) == 0

    t.put("a", 1)
    t.put("a", 2)  # обновление значения, а не дубликат
    assert len(t) == 1 and t.get("a") == 2
    t.delete("a")
    assert len(t) == 0
    try:
        t.delete("a")
        raise AssertionError("delete отсутствующего ключа обязан дать KeyError")
    except KeyError:
        pass

    # проверка коллизий в одной цепочке (удаление начала, середины и конца цепочки)
    t_coll = HashTable(capacity=8, hash_fn=bad_hash, max_load_factor=float("inf"))
    for k, v in [("apple", 1), ("apricot", 2), ("avocado", 3), ("almond", 4)]:
        t_coll.put(k, v)
    check_invariants(t_coll)
    t_coll.delete("apricot")  # середина цепочки
    t_coll.delete("apple")  # начало цепочки
    t_coll.delete("almond")  # конец цепочки
    assert len(t_coll) == 1 and t_coll.get("avocado") == 3
    check_invariants(t_coll)

    # rehash: после массовой вставки α не превышает порога, ключи не теряются
    t = HashTable()
    rng = random.Random(0)
    inserted = random_keys(rng, 100)
    for i, key in enumerate(inserted):
        t.put(key, i)
    assert len(t) == 100 and t.load_factor <= t._max_load_factor
    for i, key in enumerate(inserted):
        assert t.get(key) == i
    check_invariants(t)

    # сверка с dict на последовательности случайных операций
    t, etalon = HashTable(), {}
    keys = random_keys(rng, 40)
    for _ in range(2000):
        key, op = rng.choice(keys), rng.random()
        if op < 0.5:
            value = rng.randint(0, 999)
            t.put(key, value)
            etalon[key] = value
        elif op < 0.8:
            assert t.get(key, -1) == etalon.get(key, -1)
        elif key in etalon:
            t.delete(key)
            del etalon[key]
        assert len(t) == len(etalon)
    check_invariants(t)
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент: гистограмма длин цепочек для двух хеш-функций
# ---------------------------------------------------------------------------


def chain_length_experiment(
    seed: int, n_keys: int = 2000, capacity: int = 512
) -> dict[str, list[int]]:
    """Распределение длин цепочек: poly_hash против bad_hash на одном наборе ключей."""
    rng = random.Random(seed)
    keys = random_keys(rng, n_keys)
    distributions: dict[str, list[int]] = {}
    print(
        f"\nЭксперимент длин цепочек (n={n_keys}, бакетов={capacity}, "
        f"ожидаемое alpha={n_keys / capacity:.2f}):"
    )
    for name, fn in [("poly_hash", poly_hash), ("bad_hash", bad_hash)]:
        # ёмкость фиксирована (rehash отключён), чтобы гистограммы были сравнимы
        table = HashTable(capacity=capacity, hash_fn=fn, max_load_factor=float("inf"))
        for key in keys:
            table.put(key, 0)
        check_invariants(table)
        lengths = table.chain_lengths()
        distributions[name] = lengths
        non_empty = [x for x in lengths if x > 0]
        print(
            f"  {name:<10} max={max(lengths):>3}, "
            f"mean={statistics.mean(lengths):.2f}, "
            f"stdev={statistics.stdev(lengths):.2f}, "
            f"пустых бакетов={lengths.count(0):>3} из {capacity}, "
            f"непустых={len(non_empty)}"
        )
    return distributions


# ---------------------------------------------------------------------------
# 5. Бенчмарк: среднее время операций от α (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0]
CAPACITY = 4096  # фиксированная ёмкость: α регулируется числом ключей
N_PROBES = 1000  # число операций get/put в одном замере
REPEATS = 5


def bench(fn) -> float:
    """Медиана времени выполнения fn() по REPEATS запускам, с прогревом."""
    fn()  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> dict[str, list[tuple[float, float, float]]]:
    """Среднее время get и put при разных α + сравнение со встроенным dict."""
    rng = random.Random(seed)
    results: dict[str, list[tuple[float, float, float]]] = {
        "get": [],
        "put": [],
    }
    print(
        "\nСреднее время операций при фиксированной ёмкости "
        f"(capacity={CAPACITY}), мкс/операция:"
    )
    print(
        f"  {'alpha':>5} | {'get HashTable':>13} {'get dict':>10} | "
        f"{'put HashTable':>13} {'put dict':>10}"
    )
    print("  " + "-" * 60)

    for alpha in ALPHAS:
        n = int(CAPACITY * alpha)
        keys = random_keys(rng, n)
        table = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
        etalon: dict[str, int] = {}
        for key in keys:
            table.put(key, 0)
            etalon[key] = 0

        probes = [rng.choice(keys) for _ in range(N_PROBES)]

        def probe_get_table() -> None:
            for key in probes:
                table.get(key)

        def probe_get_dict() -> None:
            for key in probes:
                etalon.get(key)

        # Замер put при строго постоянном α (обновление существующих ключей:
        # требует прохода по цепочке длиной ~α, не меняя коэффициент загрузки)
        def probe_put_table() -> None:
            for key in probes:
                table.put(key, 1)

        def probe_put_dict() -> None:
            for key in probes:
                etalon[key] = 1

        t_get_table = bench(probe_get_table) / N_PROBES * 1e6
        t_get_dict = bench(probe_get_dict) / N_PROBES * 1e6
        t_put_table = bench(probe_put_table) / N_PROBES * 1e6
        t_put_dict = bench(probe_put_dict) / N_PROBES * 1e6

        results["get"].append((alpha, t_get_table, t_get_dict))
        results["put"].append((alpha, t_put_table, t_put_dict))

        print(
            f"  {alpha:>5.2f} | {t_get_table:>13.3f} {t_get_dict:>10.3f} | "
            f"{t_put_table:>13.3f} {t_put_dict:>10.3f}"
        )
    return results


def plot_results(
    distributions: dict[str, list[int]],
    bench_results: dict[str, list[tuple[float, float, float]]],
    out_dir: Path,
) -> None:
    """Построение гистограмм длин цепочек и графиков времени get/put от α."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib не установлен — график пропущен.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. Гистограмма длин цепочек — poly_hash
    poly_len = distributions["poly_hash"]
    ax1 = axes[0, 0]
    bins_poly = range(0, max(poly_len) + 2)
    ax1.hist(poly_len, bins=bins_poly, align="left", edgecolor="black", alpha=0.8)
    ax1.axvline(
        statistics.mean(poly_len),
        color="red",
        linestyle="--",
        label=f"Среднее α = {statistics.mean(poly_len):.2f}",
    )
    ax1.set_title("Распределение длин цепочек: poly_hash (n=2000, m=512)")
    ax1.set_xlabel("Длина цепочки")
    ax1.set_ylabel("Число бакетов")
    ax1.grid(True, linestyle="--", linewidth=0.5)
    ax1.legend()

    # 2. Гистограмма длин цепочек — bad_hash
    bad_len = distributions["bad_hash"]
    ax2 = axes[0, 1]
    ax2.hist(bad_len, bins=30, edgecolor="black", color="coral", alpha=0.8)
    ax2.set_title(
        f"Распределение длин цепочек: bad_hash (пустых: {bad_len.count(0)}/{len(bad_len)})"
    )
    ax2.set_xlabel("Длина цепочки")
    ax2.set_ylabel("Число бакетов")
    ax2.grid(True, linestyle="--", linewidth=0.5)

    # 3. Время get от α
    ax3 = axes[1, 0]
    alphas = [r[0] for r in bench_results["get"]]
    ax3.plot(
        alphas,
        [r[1] for r in bench_results["get"]],
        marker="o",
        label="HashTable.get",
    )
    ax3.plot(
        alphas,
        [r[2] for r in bench_results["get"]],
        marker="s",
        label="dict.get",
    )
    ax3.axvline(0.75, color="gray", linestyle="--", label="порог rehash α=0.75")
    ax3.set_title("Среднее время get от коэффициента загрузки α")
    ax3.set_xlabel("Коэффициент загрузки α")
    ax3.set_ylabel("Время на операцию, мкс")
    ax3.grid(True, linestyle="--", linewidth=0.5)
    ax3.legend()

    # 4. Время put от α
    ax4 = axes[1, 1]
    ax4.plot(
        alphas,
        [r[1] for r in bench_results["put"]],
        marker="o",
        label="HashTable.put",
    )
    ax4.plot(
        alphas,
        [r[2] for r in bench_results["put"]],
        marker="s",
        label="dict[k] = v",
    )
    ax4.axvline(0.75, color="gray", linestyle="--", label="порог rehash α=0.75")
    ax4.set_title("Среднее время put от коэффициента загрузки α")
    ax4.set_xlabel("Коэффициент загрузки α")
    ax4.set_ylabel("Время на операцию, мкс")
    ax4.grid(True, linestyle="--", linewidth=0.5)
    ax4.legend()

    fig.tight_layout()
    out_path = out_dir / "lab08_hash_table.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nГрафик сохранён:\n  {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="каталог для сохранения графика",
    )
    args = ap.parse_args()
    seed = 30 + args.variant
    print(f"Запуск ЛР-08: вариант {args.variant}, seed={seed}")
    random.seed(seed)
    self_check()
    distributions = chain_length_experiment(seed)
    bench_results = run_benchmarks(seed)
    plot_results(distributions, bench_results, args.out)


if __name__ == "__main__":
    main()
