"""ДЗ 4. Точный скан и поиск по случайным гиперплоскостям на данных варианта."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import random
import statistics
import time
from pathlib import Path

import numpy as np

Vector = list[float] | np.ndarray
K = 10
M_BITS = [4, 8, 12, 16]
REPEATS = 5
DATA = Path(__file__).resolve().parents[2] / "data/generated"


def read_vectors(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        ids, vectors = [], []
        for key, *coords in rows:
            if len(coords) != len(header) - 1:
                raise ValueError(f"Размерность вектора {key} не совпадает с заголовком")
            ids.append(key)
            vectors.append([float(c) for c in coords])
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"Пустая база или повтор идентификатора в {path}")
    return ids, np.array(vectors)


def cosines(query: Vector, matrix: np.ndarray) -> np.ndarray:
    """Скалярные произведения и нормы для всех строк матрицы."""
    norms = np.linalg.norm(query) * np.sqrt(np.einsum("ij,ij->i", matrix, matrix))
    if np.any(norms == 0):
        raise ValueError("Косинус для нулевого вектора не определён")
    return np.einsum("ij,j->i", matrix, query) / norms


def cosine_similarity(u: Vector, v: Vector) -> float:
    return float(cosines(u, np.asarray([v], dtype=float))[0])


def best_indices(query, matrix, indices, k):
    """В корне кучи находится худший из текущих k кандидатов."""
    if k <= 0 or len(indices) == 0:
        return []
    heap = []
    for idx, score in zip(indices, cosines(query, matrix)):
        pair = (float(score), -idx)
        if len(heap) < k:
            heapq.heappush(heap, pair)
        elif pair > heap[0]:
            heapq.heapreplace(heap, pair)
    return [-idx for _, idx in sorted(heap, reverse=True)]


def exact_top_k(query: Vector, base, k: int) -> list[int]:
    """При равной близости выигрывает меньший индекс в исходной базе."""
    return best_indices(query, np.asarray(base, dtype=float), range(len(base)), k)


def random_hyperplanes(m: int, dim: int, rng: random.Random) -> list[Vector]:
    return [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(m)]


def lsh_signature(v: Vector, planes: list[Vector] | np.ndarray) -> int:
    signature = 0
    for bit, dot in enumerate(np.dot(planes, v)):
        if dot >= 0:
            signature |= 1 << bit
    return signature


class BucketHashTable:
    """В одном слоте могут лежать разные подписи, каждая со своим списком вакансий."""

    def __init__(self, n_slots: int = 1024) -> None:
        if n_slots < 1:
            raise ValueError("Нужно хотя бы одно место под цепочку")
        self._slots: list[list[tuple[int, list[int]]]] = [[] for _ in range(n_slots)]

    def _slot_index(self, signature: int) -> int:
        return signature % len(self._slots)

    def add(self, signature: int, index: int) -> None:
        chain = self._slots[self._slot_index(signature)]
        for key, ids in chain:
            if key == signature:
                ids.append(index)
                return
        chain.append((signature, [index]))

    def get(self, signature: int) -> list[int]:
        for key, ids in self._slots[self._slot_index(signature)]:
            if key == signature:
                return ids
        return []


def lsh_top_k(query, base, k, planes, table: BucketHashTable) -> list[int]:
    ids = table.get(lsh_signature(query, planes))
    if not ids:
        return []
    subset = (
        base[ids] if isinstance(base, np.ndarray) else np.array([base[i] for i in ids])
    )
    return best_indices(query, subset, ids, k)


def recall_at_k(exact_ids: list[int], approx_ids: list[int]) -> float:
    return (
        len(set(exact_ids).intersection(approx_ids)) / len(exact_ids)
        if exact_ids
        else 0.0
    )


def _reference_cosine(u: Vector, v: Vector) -> float:
    """Эталон из стандартной библиотеки: косинус через math.fsum и math.sqrt."""
    dot = math.fsum(x * y for x, y in zip(u, v))
    norm_u = math.sqrt(math.fsum(x * x for x in u))
    norm_v = math.sqrt(math.fsum(y * y for y in v))
    return dot / (norm_u * norm_v)


def _reference_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    """Эталон точного поиска: sorted() по убыванию косинуса, при равенстве — индекс."""
    order = sorted(
        range(len(base)), key=lambda i: (-_reference_cosine(query, base[i]), i)
    )
    return order[:k]


def self_check() -> None:
    """Граничные и типовые случаи + сверка с эталонами из стандартной библиотеки."""
    # --- косинусная близость: сонаправленные, ортогональные, противоположные ---
    assert math.isclose(cosine_similarity([1.0, 0.0], [2.0, 0.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 3.0]), 0.0, abs_tol=1e-12)
    assert math.isclose(cosine_similarity([1.0, 2.0], [-1.0, -2.0]), -1.0)

    # --- точный поиск: граничные случаи ---
    assert exact_top_k([1.0, 0.0], [[5.0, 0.0]], 1) == [0]  # база из одного
    assert exact_top_k([1.0, 0.0], [[1.0, 1.0], [1.0, 0.1]], 5) == [1, 0]  # k > базы

    # --- точный поиск: сверка с эталоном sorted()+math на случайных входах ---
    rng = random.Random(0)
    for _ in range(200):
        base = [
            [rng.gauss(0.0, 1.0) for _ in range(5)] for _ in range(rng.randint(1, 40))
        ]
        query = [rng.gauss(0.0, 1.0) for _ in range(5)]
        k = rng.randint(1, len(base) + 2)
        assert exact_top_k(query, base, k) == _reference_top_k(query, base, k)

    # --- LSH-подпись: диапазон и инвариантность к масштабу ---
    planes = random_hyperplanes(6, 5, random.Random(2))
    assert len(planes) == 6 and all(len(p) == 5 for p in planes)
    vec = [0.5, -1.0, 2.0, 0.1, -0.3]
    sig = lsh_signature(vec, planes)
    assert 0 <= sig < 2**6
    assert lsh_signature([2.0 * x for x in vec], planes) == sig

    # --- собственная хеш-таблица против эталона dict (мало слотов => коллизии) ---
    table = BucketHashTable(n_slots=8)
    reference: dict[int, list[int]] = {}
    rng = random.Random(1)
    for idx in range(300):
        signature = rng.randrange(64)
        table.add(signature, idx)
        reference.setdefault(signature, []).append(idx)
    for signature in range(64):
        assert table.get(signature) == reference.get(signature, [])

    # --- recall@k: полное совпадение, пустое пересечение, половина ---
    assert recall_at_k([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert recall_at_k([1, 2, 3, 4], [5, 6, 7, 8]) == 0.0
    assert recall_at_k([1, 2, 3, 4], [1, 2, 9, 9]) == 0.5
    assert exact_top_k([1, 0], [], K) == []
    assert exact_top_k([1, 0], [[2, 0], [1, 0]], 1) == [0]
    assert exact_top_k([1, 0], [[1, 0]], 0) == []
    assert all(
        key % 8 == slot for slot, chain in enumerate(table._slots) for key, _ in chain
    )
    assert sum(len(ids) for chain in table._slots for _, ids in chain) == 300
    # Один слот проверяет коллизии. Глобальные номера кандидатов не подряд.
    small = BucketHashTable(1)
    vectors = [[-1, 0], [1, 1], [-1, -1], [1, 0]]
    planes = [[1, 0], [0, 1]]
    for i, v in enumerate(vectors):
        small.add(lsh_signature(v, planes), i)
    assert lsh_top_k([1, 0], vectors, K, planes, small) == [3, 1]
    assert lsh_top_k([1, -1], vectors, K, planes, small) == []
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент: время запроса и recall@k при разных m
#    (методика бенчмаркинга — docs/reproducibility.md)
# ---------------------------------------------------------------------------


def bench_per_query(fn, queries: list[Vector]) -> float:
    """Медиана времени одного запроса по REPEATS прогонам серии, с прогревом."""
    for q in queries:
        fn(q)  # прогрев серии
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for q in queries:
            fn(q)
        times.append((time.perf_counter() - t0) / len(queries))
    return statistics.median(times)


def draw(rows, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for label, count, elapsed, recall in rows:
        ax.scatter(
            elapsed, 100 * recall, s=55, label=f"{label} · {count:.0f} кандидатов"
        )
    ax.set(
        title="Время поиска и доля сохранённых вакансий из точной десятки",
        xlabel="Время на резюме, мкс",
        ylabel="Средний recall@10, %",
    )
    ax.margins(x=0.1, y=0.14)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "dz04_recall.png", dpi=150)
    plt.close(fig)


def run_experiment(seed: int, data: Path, out: Path):
    vacancy_ids, vacancies = read_vectors(data / "embeddings_vacancies.csv")
    resume_ids, resumes = read_vectors(data / "embeddings_resumes.csv")
    if vacancies.shape[1] != resumes.shape[1]:
        raise ValueError("Размерности резюме и вакансий различаются")
    print("Резюме и вакансии:", resumes.shape, vacancies.shape)
    exact = [exact_top_k(q, vacancies, K) for q in resumes]
    # Разметка описывает принадлежность к профессии, порядок проверяем независимо.
    truth = json.loads(
        (data / "embeddings_ground_truth.json").read_text(encoding="utf-8")
    )
    matches = truth["matches"]
    assert set(resume_ids) == set(matches)
    relevant = 0
    for rid, ids in zip(resume_ids, exact):
        assert len(set(ids)) == len(ids) == min(K, len(vacancies))
        cluster = set(matches[rid])
        relevant += sum(vacancy_ids[i] in cluster for i in ids)
    print("Релевантных по кластеру:", relevant, "/", sum(map(len, exact)))
    for i in range(0, len(resumes), max(1, len(resumes) // 10)):
        assert exact[i] == _reference_top_k(resumes[i], vacancies, K)

    t_exact = bench_per_query(lambda q: exact_top_k(q, vacancies, K), resumes)
    rows = [("Точный", len(vacancies), t_exact * 1e6, 1.0)]
    all_planes = np.array(
        random_hyperplanes(max(M_BITS), vacancies.shape[1], random.Random(seed))
    )
    for m in M_BITS:
        # Вложенные подписи позволяют изучать эффект добавления битов.
        planes = all_planes[:m]
        table = BucketHashTable(len(vacancies))
        for idx, vector in enumerate(vacancies):
            table.add(lsh_signature(vector, planes), idx)
        assert all(
            i in table.get(lsh_signature(v, planes)) for i, v in enumerate(vacancies)
        )
        candidates = [len(table.get(lsh_signature(q, planes))) for q in resumes]
        answers = [lsh_top_k(q, vacancies, K, planes, table) for q in resumes]
        assert all(
            len(set(ids)) == len(ids) == min(K, c)
            for ids, c in zip(answers, candidates)
        )
        elapsed = bench_per_query(
            lambda q: lsh_top_k(q, vacancies, K, planes, table), resumes
        )
        recall = statistics.fmean(
            recall_at_k(ids, approx) for ids, approx in zip(exact, answers)
        )
        rows.append((f"LSH m={m}", statistics.fmean(candidates), elapsed * 1e6, recall))

    print("Метод, кандидаты, мкс/запрос, recall@10")
    for row in rows:
        print(*row)
    out.mkdir(parents=True, exist_ok=True)
    draw(rows, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = ap.parse_args()
    self_check()
    info = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    if info["variant"] != args.variant or "embeddings" not in info["sets"]:
        ap.error("Проверьте вариант и наличие набора embeddings в manifest.json")
    run_experiment(30 + args.variant, args.data, args.out)


if __name__ == "__main__":
    main()
