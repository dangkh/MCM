"""Sentence embeddings (Qwen3-Embedding) of items and preference texts, L2-normalised."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from mcm.data import Dataset, display_item

_MODELS: dict = {}


def encode(texts: List[str], model_name: str) -> np.ndarray:
    import torch
    from sentence_transformers import SentenceTransformer

    if model_name not in _MODELS:
        _MODELS[model_name] = SentenceTransformer(model_name, device="cuda" if torch.cuda.is_available() else "cpu")
    return _MODELS[model_name].encode(texts, convert_to_numpy=True, normalize_embeddings=True, batch_size=128,
                                      show_progress_bar=False).astype(np.float32)


def item_text(data: Dataset, item_id: str) -> str:
    """title | category | first 200 characters of the description (title | category for Books)."""
    if data.cfg["relational"]["features"] == "embedding":
        shown = display_item(data.items, item_id)
        return f"{shown['title']} | {shown['category']}"
    item = data.items.get(item_id) or {}
    category = item.get("main_cat") or item.get("category") or ""
    category = " > ".join(category) if isinstance(category, list) else str(category)
    description = item.get("description") or ""
    description = " ".join(description) if isinstance(description, list) else str(description)
    return f"{item.get('title', '')} | {category} | {description[:200]}"


def embed_items(data: Dataset, item_ids: Iterable[str], cache: Optional[Path] = None) -> Dict[str, np.ndarray]:
    """Embeddings of item_ids. New ones are added to the cache file."""
    wanted = sorted(set(item_ids))
    known: Dict[str, np.ndarray] = {}
    if cache is not None and Path(cache).exists():
        with np.load(cache) as z:
            known = dict(zip(z["ids"].tolist(), z["emb"]))
    missing = [i for i in wanted if i not in known]
    if missing:
        print(f"[embed] {len(missing)} of {len(wanted)} items to embed", flush=True)
        known.update(zip(missing, encode([item_text(data, i) for i in missing], data.cfg["models"]["embedding"])))
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            ids = sorted(known)
            np.savez(cache, ids=np.array(ids), emb=np.stack([known[i] for i in ids]))
    return {i: known[i] for i in wanted}
