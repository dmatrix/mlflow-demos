"""Tests for the in-place singly linked list reversal utility."""

import pytest

from linked_list import Node, reverse_list


def build(values):
    """Build a linked list from ``values`` iteratively and return (head, nodes)."""
    head = None
    nodes = []
    for value in reversed(list(values)):
        head = Node(value, head)
        nodes.append(head)
    nodes.reverse()
    return head, nodes


def to_values(head):
    """Collect the values of a non-cyclic list into a Python list."""
    values = []
    current = head
    while current is not None:
        values.append(current.value)
        current = current.next
    return values


def to_nodes(head):
    """Collect the node objects of a non-cyclic list into a Python list."""
    nodes = []
    current = head
    while current is not None:
        nodes.append(current)
        current = current.next
    return nodes


def test_empty_list_returns_none():
    assert reverse_list(None) is None


def test_single_node_returns_same_object():
    node = Node(1)
    result = reverse_list(node)
    assert result is node
    assert result.next is None


def test_two_node_list_swaps_pointers():
    head, (first, second) = build([1, 2])
    result = reverse_list(head)
    assert result is second
    assert result.next is first
    assert first.next is None
    assert to_values(result) == [2, 1]


def test_multi_node_list_reverses_values():
    head, _ = build([1, 2, 3, 4, 5])
    assert to_values(reverse_list(head)) == [5, 4, 3, 2, 1]


def test_reversal_is_in_place_and_reuses_the_same_nodes():
    head, original_nodes = build([1, 2, 3, 4, 5])
    result = reverse_list(head)
    reversed_nodes = to_nodes(result)

    assert len(reversed_nodes) == len(original_nodes)
    for before, after in zip(original_nodes, reversed(reversed_nodes)):
        assert before is after

    assert reversed_nodes[-1] is original_nodes[0]
    assert original_nodes[0].next is None
    assert result is original_nodes[-1]


def test_reversing_twice_restores_the_original_list():
    head, original_nodes = build([1, 2, 3, 4, 5])
    result = reverse_list(reverse_list(head))
    assert result is head
    assert to_values(result) == [1, 2, 3, 4, 5]
    assert to_nodes(result) == original_nodes


def test_cycle_looping_back_to_head_raises():
    head, nodes = build([1, 2, 3, 4])
    nodes[-1].next = head
    with pytest.raises(ValueError):
        reverse_list(head)


def test_lasso_cycle_pointing_at_a_middle_node_raises():
    head, nodes = build([1, 2, 3, 4, 5])
    nodes[-1].next = nodes[2]
    with pytest.raises(ValueError):
        reverse_list(head)


def test_self_loop_on_a_single_node_raises():
    node = Node(1)
    node.next = node
    with pytest.raises(ValueError):
        reverse_list(node)


def test_cyclic_list_is_left_unmodified_when_raising():
    head, nodes = build([1, 2, 3, 4])
    nodes[-1].next = head
    successors_before = [node.next for node in nodes]

    with pytest.raises(ValueError):
        reverse_list(head)

    assert [node.next for node in nodes] == successors_before


def test_long_skewed_chain_reverses_without_recursion():
    size = 10_000
    head, _ = build(range(size))

    result = reverse_list(head)

    assert result.value == size - 1
    length = 0
    last = None
    current = result
    while current is not None:
        length += 1
        last = current
        current = current.next
    assert length == size
    assert last.value == 0
    assert last is head


def test_repr_is_safe_on_a_cyclic_list():
    head, nodes = build([1, 2, 3])
    nodes[-1].next = head
    assert all(isinstance(repr(node), str) for node in nodes)
    assert repr(Node(1)) == "Node(1)"
