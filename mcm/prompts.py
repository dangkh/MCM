"""The reranking prompt and the parser of its answer."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence

SYSTEM_PROMPT = "You are a recommendation ranking system. Return only the requested candidate-label ranking."

SHORTLIST_NOTE = (
    "The candidates below are a shortlist chosen by collaborative memory and are LISTED BEST FIRST: C01 is the "
    "candidate whose relation to the history best matches what users in the same situation chose next, then C02, and "
    "so on. This order is a strong prior that is usually right: keep it unless your own judgment of content fit with "
    "the history clearly prefers another candidate.")

PREFERENCE_LABELS = {"local": "Current interest (summary of the user's latest items)",
                     "global": "Long-term interest (summary of the user's whole history)"}


def preference_block(preferences: Dict[str, Optional[dict]]) -> str:
    """preferences: {"local": row, "global": row}. A scope that is left out does not appear in the prompt."""
    lines = []
    for scope, label in PREFERENCE_LABELS.items():
        if scope in preferences:
            row = preferences[scope] or {}
            keywords = ", ".join(map(str, row.get("attributes") or []))
            lines += [f"{label}: {(row.get('preference') or '').strip() or 'Not provided.'}", f"  keywords: {keywords or '-'}"]
    return "\n".join(lines) or "Not provided."


def rerank_prompt(history: List[Dict[str, str]], candidates: List[Dict[str, str]],
                  preferences: Dict[str, Optional[dict]]) -> str:
    """history: oldest first. candidates: the shortlist, best first by the scorer. Both as {title, category}."""
    n = len(candidates)
    history_lines = "\n".join(f"{i}. {x['title']} | {x['category']}" for i, x in enumerate(history, 1))
    candidate_lines = "\n".join(f"[C{i:02d}] {x['title']} | {x['category']}" for i, x in enumerate(candidates, 1))
    return f"""You are ranking candidate items for the user's NEXT choice.

AVAILABLE SIGNALS

1) RECENT HISTORY
This is the user's observed item history (older to newer). It is the PRIMARY evidence.

{history_lines}

2) LATEST OBSERVED BEHAVIOR — WHAT the user currently prefers
{preference_block(preferences)}

3) ADDITIONAL BEHAVIOR GUIDANCE — possible HOW evolution of the current preference
{json.dumps({"shortlist_note": SHORTLIST_NOTE}, ensure_ascii=False, indent=2)}

INTERPRETATION RULES
- Use only the signals that are provided.
- RECENT HISTORY is the primary evidence. Match candidates directly against the history
  titles: the same series/franchise, creator/artist, platform/format and item type
  (e.g. a game vs. an accessory) are strong signals.
- The LATEST OBSERVED BEHAVIOR is a short, possibly lossy summary of the latest items;
  use it together with the history, never instead of it.
- If ADDITIONAL BEHAVIOR GUIDANCE is provided, interpret it RELATIVE TO the latest
  observed behavior. It describes HOW the current preference is expected to evolve,
  not a specific content identity.
- Do NOT replace the target user's semantic preference with content from another user.
- Candidates are listed best first by collaborative memory (see the note above).
- Base matching only on information actually shown in history, behavior, transition,
  title, and category.
- CANDIDATE LABELS follow the collaborative-memory order (C01 = its best).

CANDIDATE ITEMS

{candidate_lines}

DECISION PROCEDURE
1. Infer the target user's current preference from the history first, refined by the
   latest behavior summary.
2. If additional behavior guidance is provided, apply its mechanism/scope/trajectory to that
   current semantic preference.
3. Rank candidates that best match the resulting expected NEXT preference, preferring
   direct title-level matches with the history.
4. Rank all remaining candidates by decreasing compatibility.

OUTPUT REQUIREMENTS
- Rank ALL {n} candidate labels exactly once.
- Use ONLY C01, C02, ..., C{n:02d}.
- Do NOT output bare integers such as 1, 2, 3.
- Do NOT repeat any candidate label.
- Do NOT omit any candidate label.
- Return one JSON object with "ranking" and "reasoning" fields.
- "ranking" must be a list of exactly {n} quoted candidate labels, best first.
- "reasoning" must be one short sentence (at most 25 words).
- Do not output item IDs, item titles in the ranking list, code fences or a second answer.
- Apostrophes do not need escaping in JSON strings.
Return ALL labels; do not stop after the top few candidates.
"""


def _first_json(text: str) -> Any:
    """The first complete JSON object or list in the text."""
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.I)
    starts = [p for p in (text.find("{"), text.find("[")) if p >= 0]
    if not starts:
        raise ValueError("no JSON value")
    return json.JSONDecoder(strict=False).raw_decode(text, min(starts))[0]


def parse_ranking(answer: str, n: int) -> List[int]:
    """Candidate positions (0-based) in the order of the answer. Invalid and repeated labels are dropped;
    an answer that cannot be read gives an empty list."""
    try:
        value = _first_json(answer)
    except ValueError:
        try:
            value = _first_json(answer.replace("\\'", "'"))
        except ValueError:
            return []
    labels: Sequence[Any] = value.get("ranking", []) if isinstance(value, dict) else value
    order: List[int] = []
    for label in labels if isinstance(labels, list) else []:
        match = re.fullmatch(r"C(\d{2,3})", label) if isinstance(label, str) else None
        position = int(match.group(1)) - 1 if match else -1
        if 0 <= position < n and position not in order:
            order.append(position)
    return order
