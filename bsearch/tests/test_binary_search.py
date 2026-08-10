from bisect import bisect_left as std_bisect_left
from bisect import bisect_right as std_bisect_right
from dataclasses import dataclass
from math import ceil, log2
import random

import pytest

from bsearch import (
    binary_search,
    binary_search_first,
    binary_search_last,
    bisect_left,
    bisect_right,
)


SEARCH_FUNCTIONS = [binary_search, binary_search_first, binary_search_last]


@pytest.mark.parametrize(
    ("items", "target", "expected"),
    [
        ([], 1, -1),
        ([7], 7, 0),
        ([7], 6, -1),
        ([7], 8, -1),
        ([1, 2], 1, 0),
        ([1, 2], 2, 1),
        ([1, 2], 0, -1),
        ([1, 2], 3, -1),
        ([-5, -2, 0, 3, 9], -5, 0),
        ([-5, -2, 0, 3, 9], 9, 4),
        ([-5, -2, 0, 3, 9], -8, -1),
        ([-5, -2, 0, 3, 9], 12, -1),
        ([1, 3, 5, 7], 5, 2),
        ([1, 3, 5, 7, 9], 7, 3),
        ([1, 2, 2, 2, 4], 2, 2),
        ([4, 4, 4, 4], 4, 1),
        ([4, 4, 4, 4], 3, -1),
        ([0.1, 0.2, 0.3], 0.2, 1),
        ([0.1, 0.2, 0.3], 0.1 + 0.2, -1),
        (["ant", "bee", "cat"], "bee", 1),
    ],
)
def test_binary_search_returns_a_matching_index(items, target, expected):
    result = binary_search(items, target)
    assert result == expected or (expected >= 0 and items[result] == target)


@pytest.mark.parametrize(
    ("items", "target", "left", "right"),
    [
        ([], 3, 0, 0),
        ([3], 2, 0, 0),
        ([3], 3, 0, 1),
        ([3], 4, 1, 1),
        ([1, 4], 0, 0, 0),
        ([1, 4], 1, 0, 1),
        ([1, 4], 2, 1, 1),
        ([1, 4], 4, 1, 2),
        ([1, 4], 9, 2, 2),
        ([1, 2, 2, 2, 5], 2, 1, 4),
        ([1, 2, 2, 2, 5], 3, 4, 4),
        ([1, 1, 1], 1, 0, 3),
        ([-3, -1, 0, 2], -2, 1, 1),
        ([-3, -1, 0, 2], 0, 2, 3),
        (["ant", "bee", "bee", "cat"], "bee", 1, 3),
    ],
)
def test_bisect_insertion_points(items, target, left, right):
    assert bisect_left(items, target) == left
    assert bisect_right(items, target) == right


@pytest.mark.parametrize("function", SEARCH_FUNCTIONS)
def test_search_variants_handle_empty_and_missing(function):
    assert function([], 10) == -1
    assert function([1, 3, 5], 4) == -1


@pytest.mark.parametrize(
    ("items", "expected_index"),
    [((1, 2, 3), 1), (range(10), 2)],
)
def test_non_list_sequences_work(items, expected_index):
    assert binary_search(items, 2) == expected_index
    assert bisect_left(items, 2) == expected_index
    assert bisect_right(items, 2) == expected_index + 1


@pytest.mark.parametrize(
    ("items", "target", "first", "last"),
    [
        ([1, 2, 2, 2, 4], 2, 1, 3),
        ([5, 5], 5, 0, 1),
        ([1, 3, 5], 4, -1, -1),
        ([], 1, -1, -1),
    ],
)
def test_first_and_last_occurrence(items, target, first, last):
    assert binary_search_first(items, target) == first
    assert binary_search_last(items, target) == last


@dataclass(frozen=True)
class Record:
    rank: int
    name: str


@pytest.mark.parametrize(
    ("function", "target", "expected"),
    [
        (binary_search_first, 1, 0),
        (binary_search_last, 1, 1),
        (bisect_left, 2, 2),
        (bisect_right, 1, 2),
    ],
)
def test_key_extraction(function, target, expected):
    records = [Record(1, "alpha"), Record(1, "beta"), Record(3, "gamma")]
    assert function(records, target, key=lambda record: record.rank) == expected


def test_binary_search_key_extraction_returns_a_matching_record():
    records = [Record(1, "alpha"), Record(1, "beta"), Record(3, "gamma")]
    index = binary_search(records, 1, key=lambda record: record.rank)
    assert index in (0, 1)


@pytest.mark.parametrize("function", SEARCH_FUNCTIONS + [bisect_left, bisect_right])
def test_all_elements_identical(function):
    result = function([8] * 101, 8)
    if function is binary_search:
        assert 0 <= result < 101
    elif function is binary_search_first:
        assert result == 0
    elif function is binary_search_last:
        assert result == 100
    elif function is bisect_left:
        assert result == 0
    else:
        assert result == 101


def test_unsorted_input_is_not_silently_sorted():
    assert binary_search([3, 1, 2], 3) == -1


@pytest.mark.parametrize("function", SEARCH_FUNCTIONS + [bisect_left, bisect_right])
@pytest.mark.parametrize("bad_items", [None, 42, object()])
def test_invalid_items_raise_type_error(function, bad_items):
    with pytest.raises(TypeError):
        function(bad_items, 1)


def test_large_input_uses_logarithmic_number_of_key_probes():
    items = list(range(100_000))
    probes = 0

    def counting_key(value):
        nonlocal probes
        probes += 1
        return value

    assert binary_search(items, 99_999, key=counting_key) == 99_999
    assert probes <= ceil(log2(len(items))) + 2


@pytest.mark.parametrize("seed", [0])
def test_bisect_matches_stdlib_on_random_sorted_inputs(seed):
    rng = random.Random(seed)
    for _ in range(100):
        items = sorted(rng.choices(range(-20, 21), k=rng.randrange(0, 80)))
        target = rng.randrange(-25, 26)
        assert bisect_left(items, target) == std_bisect_left(items, target)
        assert bisect_right(items, target) == std_bisect_right(items, target)


@pytest.mark.parametrize("seed", [0])
def test_binary_search_membership_matches_in(seed):
    rng = random.Random(seed)
    for _ in range(100):
        items = sorted(rng.choices(range(-20, 21), k=rng.randrange(0, 80)))
        target = rng.randrange(-25, 26)
        index = binary_search(items, target)
        assert (index != -1) == (target in items)
        if index != -1:
            assert items[index] == target
