"""Small, iterative singly-linked-list utilities."""

from typing import Optional


class Node:
    """A singly-linked-list node."""

    def __init__(self, value, next: Optional["Node"] = None):
        self.value = value
        self.next = next

    def __repr__(self) -> str:
        """Represent only this node, even when it belongs to a cycle."""
        return f"Node({self.value!r})"


def reverse_list(head: Optional[Node]) -> Optional[Node]:
    """Reverse an acyclic linked list in place and return its new head."""
    slow = head
    fast = head
    while fast is not None and fast.next is not None:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            raise ValueError("cannot reverse a cyclic linked list")

    previous = None
    current = head
    while current is not None:
        following = current.next
        current.next = previous
        previous = current
        current = following
    return previous
