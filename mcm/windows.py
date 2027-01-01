"""Split a user's recent train history into windows of consecutive items.

Only train items are used. Items without a title are skipped. When the number of items is not a
multiple of the window size, the last window overlaps the one before it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class Window:
    items: List[str]
    end: int            # number of train items up to and including the last item of the window


def has_title(items: Dict[str, dict], item_id: str) -> bool:
    item = items.get(item_id)
    if not isinstance(item, dict):
        return False
    title = item.get("title")
    return isinstance(title, str) and bool(title.strip())


def make_windows(train: List[str], items: Dict[str, dict], history_size: int = 20, size: int = 3) -> List[Window]:
    first = max(0, len(train) - history_size)
    positions = [p for p in range(first, len(train)) if has_title(items, train[p])]
    if not positions:
        return []
    if len(positions) < size:
        chunks = [positions]
    else:
        chunks = [positions[i:i + size] for i in range(0, len(positions) // size * size, size)]
        if len(positions) % size:
            chunks.append(positions[-size:])
    return [Window([train[p] for p in chunk], chunk[-1] + 1) for chunk in chunks]
