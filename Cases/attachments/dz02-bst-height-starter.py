"""ДЗ 2. Высота BST, средняя глубина и время успешного поиска."""

from __future__ import annotations

import argparse
import math
import random
import runpy
import statistics
import sys
import time
from pathlib import Path

# ЛР 5 изменяет глобальный лимит рекурсии. В эксперименте все обходы итеративны.
lab_path = Path(__file__).resolve().parents[2] / "M3-trees/lab05-bst-variant01.py"
limit = sys.getrecursionlimit()
try:
    lab = runpy.run_path(str(lab_path))
finally:
    sys.setrecursionlimit(limit)
Node, BST = lab["Node"], lab["BST"]


def insert_iter(root: Node | None, key: int) -> Node:
    """Вставка из ЛР 5 игнорирует дубликаты и спускается по дереву в цикле."""
    tree = BST()
    tree.root = root
    tree.insert(key)
    return tree.root


def build_bst(keys: list[int]) -> Node | None:
    tree = BST()
    for key in keys:
        tree.insert(key)
    return tree.root


def depths(root: Node | None):
    """Явный стек пар (узел, расстояние от корня в рёбрах)."""
    if root is None:
        return
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        yield depth
        if node.left:
            stack.append((node.left, depth + 1))
        if node.right:
            stack.append((node.right, depth + 1))


def tree_height(root: Node | None) -> int:
    return max(depths(root), default=-1)


def sum_depths(root: Node | None) -> int:
    return sum(depths(root))


def count_nodes(root: Node | None) -> int:
    return sum(1 for _ in depths(root))


def avg_depth(root: Node | None) -> float:
    return sum_depths(root) / count_nodes(root) if root else 0.0


def inorder_keys(root: Node | None) -> list[int]:
    result = []
    stack = []
    node = root
    while stack or node:
        while node:
            stack.append(node)
            node = node.left
        node = stack.pop()
        result.append(node.key)
        node = node.right
    return result


def self_check() -> None:
    """Граничные деревья, аналитические значения, сверка с эталоном sorted()."""
    # Граничные случаи: пустое дерево и один узел
    assert tree_height(None) == -1
    assert avg_depth(None) == 0.0
    single = build_bst([42])
    assert tree_height(single) == 0
    assert count_nodes(single) == 1

    # Типовой случай: [2, 1, 3] — идеально сбалансированное дерево из 3 узлов
    small = build_bst([2, 1, 3])
    assert tree_height(small) == 1
    assert sum_depths(small) == 2  # 0 (корень) + 1 + 1

    # Вырожденный случай: упорядоченные ключи 1..n дают "список"
    n = 100
    degenerate = build_bst(list(range(1, n + 1)))
    assert tree_height(degenerate) == n - 1
    assert avg_depth(degenerate) == (n - 1) / 2  # (0+1+...+(n-1)) / n

    # Сверка с эталоном стандартной библиотеки: инвариант BST —
    # in-order-обход совпадает с sorted() на случайных наборах ключей
    rng = random.Random(0)
    for _ in range(200):
        keys = rng.sample(range(-1000, 1000), rng.randint(1, 60))
        root = build_bst(keys)
        assert inorder_keys(root) == sorted(keys)
        assert count_nodes(root) == len(keys)
    assert inorder_keys(insert_iter(small, 2)) == [1, 2, 3]
    assert tree_height(build_bst(list(range(100, 0, -1)))) == 99
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент и каркас замеров (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [100, 300, 1_000, 3_000, 10_000]  # геометрический шаг, n до 10^4
REPEATS = 5


N_QUERIES = 500


def ordered_keys(n: int) -> list[int]:
    return list(range(1, n + 1))


def random_keys(n: int, rng: random.Random) -> list[int]:
    return rng.sample(range(1, n + 1), n)


def bench_search(root: Node | None, queries: list[int]) -> float:
    """Медиана времени серии одинаковых для двух деревьев запросов, секунды."""
    tree = BST()
    tree.root = root
    assert all(tree.search(q) for q in queries)
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        for q in queries:
            tree.search(q)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def plot_results(rows, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, column, title in zip(axes, (1, 2), ("Высота", "Средняя глубина")):
        ax.loglog(SIZES, [row[column] for row in rows], "o-", label="Перестановка")
        ax.loglog(
            SIZES, [row[column + 2] for row in rows], "s-", label="По возрастанию"
        )
        ax.loglog(SIZES, [math.log2(n) for n in SIZES], "--", label="log₂ n")
        ax.loglog(SIZES, SIZES, "k:", label="n")
        ax.set(title=title, xlabel="Количество ключей", ylabel="Количество рёбер")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
    fig.suptitle("Одинаковые ключи в BST при двух порядках вставки")
    fig.tight_layout()
    fig.savefig(out / "dz02_bst.png", dpi=150)
    plt.close(fig)


def run_experiment(seed: int, out: Path) -> None:
    rng = random.Random(seed)
    rows = []
    print("n h_rand d_rand h_asc d_asc log2(n) search_rand_us search_asc_us")
    for n in SIZES:
        keys = ordered_keys(n)
        shuffled = build_bst(random_keys(n, rng))
        chain = build_bst(keys)
        assert inorder_keys(shuffled) == inorder_keys(chain) == keys
        assert tree_height(chain) == n - 1 and avg_depth(chain) == (n - 1) / 2
        queries = rng.choices(keys, k=N_QUERIES)
        row = (
            n,
            tree_height(shuffled),
            avg_depth(shuffled),
            tree_height(chain),
            avg_depth(chain),
            math.log2(n),
            bench_search(shuffled, queries) * 1e6 / N_QUERIES,
            bench_search(chain, queries) * 1e6 / N_QUERIES,
        )
        rows.append(row)
        print(*(round(value, 3) for value in row))
    out.mkdir(parents=True, exist_ok=True)
    plot_results(rows, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = ap.parse_args()
    self_check()
    run_experiment(30 + args.variant, args.out)


if __name__ == "__main__":
    main()
