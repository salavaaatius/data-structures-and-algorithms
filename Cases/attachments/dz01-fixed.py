"""QuickSort с трёхсторонним разбиением и ограничением глубины."""

from heapq import heapify, heappop


def quicksort(data: list[int]) -> list[int]:
    """Возвращает новую последовательность. В худшем случае O(n log n)."""
    result = data.copy()

    def sort_range(lo: int, hi: int, budget: int) -> None:
        # Полуинтервал [lo, hi). На глубоком пути переходим к куче.
        if hi - lo < 2:
            return
        if budget == 0:
            heap = result[lo:hi]
            heapify(heap)
            for i in range(lo, hi):
                result[i] = heappop(heap)
            return

        pivot = result[(lo + hi) // 2]
        left, cursor, right = lo, lo, hi
        # До left ключи меньше опоры, от left до cursor равны ей.
        # Начиная с right ключи больше опоры. Осталось проверить [cursor, right).
        while cursor < right:
            if result[cursor] < pivot:
                result[cursor], result[left] = result[left], result[cursor]
                left += 1
                cursor += 1
            elif result[cursor] > pivot:
                right -= 1
                result[cursor], result[right] = result[right], result[cursor]
            else:
                cursor += 1
        sort_range(lo, left, budget - 1)
        sort_range(right, hi, budget - 1)

    sort_range(0, len(result), 2 * len(result).bit_length())
    return result
