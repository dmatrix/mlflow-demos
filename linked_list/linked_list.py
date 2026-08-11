"""Singly linked list node and an in-place, iterative reversal utility.

Standard library only — this module imports nothing at all.
"""


class Node:
    """A singly linked list node holding a value and a pointer to the next node."""

    __slots__ = ("value", "next")

    def __init__(self, value, next=None):
        self.value = value
        self.next = next

    def __repr__(self):
        """Return a representation that never walks past the immediate successor.

        Cycle-safe by construction: only ``self.value`` and the successor's
        ``value`` are read, so a cyclic list can neither loop forever nor
        recurse into a stack overflow.
        """
        if self.next is None:
            return f"Node({self.value!r})"
        return f"Node({self.value!r}, next={self.next.value!r})"


def _has_cycle(head):
    """Return True if the list starting at ``head`` contains a cycle.

    Floyd's tortoise-and-hare: a slow pointer advances one node per step and a
    fast pointer two. If a cycle exists the fast pointer eventually laps the
    slow one and they meet; otherwise the fast pointer runs off the end. Uses
    two pointers and no auxiliary container, so it is O(n) time and O(1) space.
    """
    slow = head
    fast = head
    while fast is not None and fast.next is not None:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            return True
    return False


def reverse_list(head):
    """Reverse a singly linked list in place and return the new head.

    The list is reversed by relinking ``next`` pointers only: the same ``Node``
    objects are reused, no new nodes are allocated, and no intermediate list,
    deque, or other container of nodes or values is built. The implementation
    is iterative — never recursive — so arbitrarily long chains are safe.
    O(n) time, O(1) extra space.

    Cycle behavior: a cyclic list has no valid reversal and a naive pointer
    walk over one would never terminate, so cycles are rejected rather than
    traversed. The whole list is checked up front with Floyd's
    tortoise-and-hare detection (two pointers, no visited set, so the O(1)
    space guarantee holds); if a cycle is found a ``ValueError`` is raised
    *before any pointer is mutated*, leaving the input list exactly as it was.
    This covers both a full loop back to the head and a lasso/rho shape whose
    tail points at some interior node.

    Args:
        head: The first ``Node`` of the list, or ``None`` for an empty list.

    Returns:
        The new head ``Node`` — the former tail — or ``None`` if ``head`` was
        ``None``.

    Raises:
        ValueError: If the list contains a cycle. The list is left unmodified.
    """
    if _has_cycle(head):
        raise ValueError(
            "cannot reverse a linked list that contains a cycle; "
            "the list was left unmodified"
        )

    previous = None
    current = head
    while current is not None:
        following = current.next
        current.next = previous
        previous = current
        current = following
    return previous
