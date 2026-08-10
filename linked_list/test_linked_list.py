"""Tests for the in-place singly-linked-list reversal."""

import pytest

from linked_list import Node, reverse_list


def build_list(values):
    """Build a list and return its head plus the nodes in original order."""
    nodes = [Node(value) for value in values]
    for current, following in zip(nodes, nodes[1:]):
        current.next = following
    return (nodes[0] if nodes else None), nodes


def collect_values(head, limit=100_001):
    """Collect values iteratively, failing instead of hanging on a cycle."""
    values = []
    current = head
    while current is not None and len(values) < limit:
        values.append(current.value)
        current = current.next
    assert current is None, "list traversal exceeded the safety bound"
    return values


def test_empty_list():
    assert reverse_list(None) is None


def test_single_node_is_reused_and_terminated():
    node = Node("only")

    result = reverse_list(node)

    assert result is node
    assert result.next is None


def test_two_node_list_reverses_in_place():
    head, nodes = build_list([1, 2])

    result = reverse_list(head)

    assert collect_values(result) == [2, 1]
    assert result is nodes[1]
    assert result.next is nodes[0]
    assert result.next.next is None


def test_multi_node_list_reverses_in_place():
    head, nodes = build_list([1, 2, 3, 4, 5])

    result = reverse_list(head)

    assert collect_values(result) == [5, 4, 3, 2, 1]
    assert [result, result.next, result.next.next, result.next.next.next, result.next.next.next.next] == nodes[::-1]
    assert result.next.next.next.next.next is None


@pytest.mark.parametrize("cycle_at", [0, 2])
def test_cycle_is_rejected_without_mutating_links(cycle_at):
    head, nodes = build_list([1, 2, 3, 4, 5])
    nodes[-1].next = nodes[cycle_at]
    original_links = [(node, node.next) for node in nodes]

    with pytest.raises(ValueError, match="cyclic"):
        reverse_list(head)

    assert [(node, node.next) for node in nodes] == original_links


def test_long_list_reverses_iteratively():
    head, nodes = build_list(range(100_000))

    result = reverse_list(head)

    assert result.value == 99_999
    assert collect_values(result) == list(reversed(range(100_000)))
    assert result.next is not None
    tail = result
    while tail.next is not None:
        tail = tail.next
    assert tail.value == 0
    assert tail.next is None
    assert len(nodes) == 100_000


def test_double_reversal_restores_original_order_and_nodes():
    head, nodes = build_list(["a", "b", "c", "d"])

    restored = reverse_list(reverse_list(head))

    assert collect_values(restored) == ["a", "b", "c", "d"]
    assert restored is nodes[0]
    assert [restored, restored.next, restored.next.next, restored.next.next.next] == nodes
    assert restored.next.next.next.next is None
