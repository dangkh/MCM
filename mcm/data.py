"""Dataset loading.

data/<dataset>/
    items.json(.gz)            {item_id: {title, main_cat, description, ...}}   (scripts/, see README)
    user_sequences.json.gz     {user_id: {train: [...], val: [...], test: [...]}}
    user_negatives.json.gz     {user_id: {val_neg: [...], test_neg: [...]}}
    users.json                 evaluation users (also the memory users)
    candidates.json            {user_id: {target: [item_id], candidates: [20 item_ids]}}
"""
from __future__ import annotations

import ast
import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcm.config import ROOT, load_config


def read_json(path: Path) -> Any:
    """Read <path>, or <path>.gz when only the compressed file exists."""
    path = Path(path)
    if path.suffix != ".gz" and not path.exists():
        path = path.with_name(path.name + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any, **kwargs: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, **kwargs)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Dataset:
    """Items, sequences, negatives, evaluation users and their fixed candidates."""

    def __init__(self, name: str, root: Optional[Path] = None):
        self.name = name
        self.cfg = load_config(name)
        self.dir = Path(root or ROOT / "data") / name
        items_path = self.dir / "items.json"
        if not items_path.exists() and not items_path.with_name("items.json.gz").exists():
            raise FileNotFoundError(f"{items_path} not found: build it first (README, section 'Data')")
        self.items: Dict[str, dict] = {str(k): v for k, v in read_json(items_path).items()}
        self.sequences = {str(u): {part: [str(x) for x in ids] for part, ids in s.items()}
                          for u, s in read_json(self.dir / "user_sequences.json").items()}
        self.negatives = {str(u): {part: [str(x) for x in ids] for part, ids in n.items()}
                          for u, n in read_json(self.dir / "user_negatives.json").items()}
        self.users = [str(u) for u in read_json(self.dir / "users.json")]
        rows = read_json(self.dir / "candidates.json")
        self.candidates = {u: [str(x) for x in rows[u]["candidates"]] for u in self.users}
        self.target = {u: str(rows[u]["target"][0]) for u in self.users}
        for u in self.users:
            if [self.target[u]] != self.sequences[u]["test"] or self.candidates[u].count(self.target[u]) != 1:
                raise ValueError(f"user {u}: the candidates do not match the held-out test item")

    def train(self, user: str) -> List[str]:
        return self.sequences[user]["train"]

    def owned(self, user: str) -> set:
        """Every item the user interacted with, in any split."""
        return {x for ids in self.sequences[user].values() for x in ids}


def _category_list(value: Any) -> Any:
    if isinstance(value, str) and value.startswith("["):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return value


def category_path(item: dict) -> str:
    """Category path without its first level (the store department), for the preference prompts."""
    value = _category_list(item.get("category") or item.get("categories") or item.get("main_cat") or "")
    if isinstance(value, list):
        return " > ".join(value[1:] if len(value) > 1 else value)
    return str(value)


def display_item(items: Dict[str, dict], item_id: str) -> Dict[str, str]:
    """Title and category as shown to the ranking LLM."""
    item = items.get(item_id) or {}
    category = item.get("main_cat") or item.get("category") or item.get("categories") or "Unknown"
    if isinstance(category, list):
        if category and isinstance(category[0], list):
            category = category[0]
        category = " > ".join(str(v) for v in category[:5])
    return {"item_id": item_id, "title": str(item.get("title") or item.get("name") or f"Item {item_id}"),
            "category": str(category)}
