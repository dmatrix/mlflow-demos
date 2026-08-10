"""Binary search helpers for ascending-sorted sequences."""

from collections.abc import Callable, Sequence
from typing import Any, TypeVar

T = TypeVar("T")


def _key_function(key: Callable[[T], Any] | None) -> Callable[[T], Any]:
    return key if key is not None else lambda value: value


def binary_search(
    items: Sequence[T],
    target: T,
    *,
    key: Callable[[T], Any] | None = None,
) -> int:
    """Return an index containing ``target``, or ``-1`` when it is absent.

    ``items`` must be sorted in ascending order according to ``key`` (or by
    the items themselves when ``key`` is omitted). The search uses the closed
    interval invariant ``lo <= candidate <= hi``; after each comparison, the
    discarded half is removed from that interval. If the input is unsorted,
    behavior is undefined: this function does not sort or validate it.

    When ``key`` is supplied, it is applied to sequence elements and
    ``target`` is compared directly to the resulting key values.
    """
    item_key = _key_function(key)
    lo = 0
    hi = len(items) - 1

    while lo <= hi:
        mid = lo + (hi - lo) // 2
        value = item_key(items[mid])
        if value == target:
            return mid
        if value < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


def bisect_left(
    items: Sequence[T],
    target: T,
    *,
    key: Callable[[T], Any] | None = None,
) -> int:
    """Return the leftmost insertion point for ``target``.

    The ascending-sorted input is treated as a half-open interval ``[lo, hi)``
    and the result is the first index whose key is greater than or equal to
    ``target``. Unsorted input has undefined behavior; it is not sorted or
    validated. With ``key``, the key is applied to elements, not ``target``.
    """
    item_key = _key_function(key)
    lo = 0
    hi = len(items)

    while lo < hi:
        mid = lo + (hi - lo) // 2
        if item_key(items[mid]) < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def bisect_right(
    items: Sequence[T],
    target: T,
    *,
    key: Callable[[T], Any] | None = None,
) -> int:
    """Return the rightmost insertion point for ``target``.

    The ascending-sorted input is treated as a half-open interval ``[lo, hi)``
    and the result is the first index whose key is greater than ``target``.
    Unsorted input has undefined behavior; it is not sorted or validated. With
    ``key``, the key is applied to elements, not ``target``.
    """
    item_key = _key_function(key)
    lo = 0
    hi = len(items)

    while lo < hi:
        mid = lo + (hi - lo) // 2
        if target < item_key(items[mid]):
            hi = mid
        else:
            lo = mid + 1
    return lo


def binary_search_first(
    items: Sequence[T],
    target: T,
    *,
    key: Callable[[T], Any] | None = None,
) -> int:
    """Return the first index matching ``target``, or ``-1`` if absent.

    Input must be ascending-sorted according to ``key``; unsorted input has
    undefined behavior. The search uses ``bisect_left`` and verifies the
    candidate because an insertion point alone does not prove a match.
    """
    index = bisect_left(items, target, key=key)
    if index < len(items) and _key_function(key)(items[index]) == target:
        return index
    return -1


def binary_search_last(
    items: Sequence[T],
    target: T,
    *,
    key: Callable[[T], Any] | None = None,
) -> int:
    """Return the last index matching ``target``, or ``-1`` if absent.

    Input must be ascending-sorted according to ``key``; unsorted input has
    undefined behavior. The search uses ``bisect_right`` and verifies the
    preceding candidate because an insertion point alone does not prove a
    match.
    """
    index = bisect_right(items, target, key=key) - 1
    if index >= 0 and _key_function(key)(items[index]) == target:
        return index
    return -1
