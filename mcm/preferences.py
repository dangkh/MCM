"""Generate the preference summaries with an LLM (one call per window and scope).

  local    what the user is into at this moment: the current window, with earlier items as context
  global   what the user is generally into: every train item up to the end of the window

    python -m mcm.preferences --dataset CDs --scope local
    python -m mcm.preferences --dataset CDs --scope global

Writes preferences/<dataset>/<scope>.jsonl, one row per (user, window). An interrupted run resumes.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

from mcm.config import ROOT
from mcm.data import Dataset, category_path, read_jsonl
from mcm.windows import Window, make_windows

SCOPES = ("local", "global")
ANSWER_FORMAT = 'Answer with JSON only: {"preference": "<1-2 sentences>", "attributes": ["<3-6 short keywords>"]}'


def local_prompt(data: Dataset, windows: List[Window], j: int) -> str:
    def line(x: str) -> str:
        return f"  - {data.items[x]['title'].strip()} | {category_path(data.items[x]) or 'Unknown'}"

    earlier = list(dict.fromkeys(x for w in windows[:j] for x in w.items))[-data.cfg["preference"]["context_items"]:]
    context = "\n".join(map(line, earlier)) or "  (none)"
    current = "\n".join(map(line, windows[j].items))
    return ("Below are items a user purchased, oldest first.\n\n"
            f"Earlier items (context only):\n{context}\n\n"
            f"CURRENT WINDOW (the {data.cfg['window_size']} most recent items):\n{current}\n\n"
            "Describe the user's preference AT THIS MOMENT: what they are currently into, based mainly on the current "
            "window and using the earlier items only as context. Be specific (genre, topic, style, platform, "
            "author/artist, series, format). Do not recommend or predict specific items.\n" + ANSWER_FORMAT)


def global_prompt(data: Dataset, user: str, window: Window) -> str:
    def line(x: str) -> str:
        item = data.items.get(x) or {}
        return f"  - {item.get('title', '')} | {category_path(item)}"

    history, cap = data.train(user)[:window.end], data.cfg["preference"]["global_max_items"]
    note = f" (the most recent {cap} of {len(history)})" if len(history) > cap else ""
    return (f"Below are all items a user has purchased so far{note}, oldest first:\n" + "\n".join(map(line, history[-cap:]))
            + "\n\nDescribe the user's overall preference profile across their whole history: what they are generally "
            "into. Be specific (genre, topic, style, platform, author/artist, series, format). Do not recommend or "
            "predict specific items.\n" + ANSWER_FORMAT)


def parse_answer(text: str) -> Tuple[str, List[str]]:
    """(preference, attributes). Text that is not valid JSON is kept as the preference."""
    match = re.search(r"\{.*\}", text, re.S)
    try:
        answer = json.loads(match.group(0))
        return str(answer.get("preference", "")), [str(x) for x in (answer.get("attributes") or [])]
    except (AttributeError, TypeError, ValueError):
        return text.strip()[:400], []


def preference_path(dataset: str, scope: str, root: Path = None) -> Path:
    return Path(root or ROOT / "preferences") / dataset / f"{scope}.jsonl"


def load_preferences(dataset: str, scope: str, root: Path = None) -> Dict[Tuple[str, int], dict]:
    path = preference_path(dataset, scope, root)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run python -m mcm.preferences --dataset {dataset} --scope {scope}")
    return {(str(r["user_id"]), int(r["window"])): r for r in read_jsonl(path)}


def preference_text(row: dict) -> str:
    return f"{row['preference']} | {', '.join(map(str, row['attributes'] or []))}"


def build_prompts(data: Dataset, scope: str) -> List[Tuple[str, int, str]]:
    jobs = []
    for user in data.users:
        windows = make_windows(data.train(user), data.items, data.cfg["history_size"], data.cfg["window_size"])
        for j, window in enumerate(windows):
            prompt = local_prompt(data, windows, j) if scope == "local" else global_prompt(data, user, window)
            jobs.append((user, j, prompt))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--scope", required=True, choices=SCOPES)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out-root", type=Path, help="default: preferences/")
    parser.add_argument("--print-prompt", action="store_true", help="print the first prompt and stop")
    args = parser.parse_args()
    data = Dataset(args.dataset, args.data_root)
    jobs = build_prompts(data, args.scope)
    if args.print_prompt:
        print(jobs[0][2])
        return
    path = preference_path(args.dataset, args.scope, args.out_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set(load_preferences(args.dataset, args.scope, args.out_root)) if path.exists() else set()
    jobs = [job for job in jobs if job[:2] not in done]
    print(f"[preferences] {args.dataset} {args.scope}: {len(jobs)} windows to do, {len(done)} already done", flush=True)
    if not jobs:
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, cfg = data.cfg["models"]["preference"], data.cfg["preference"]
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    with open(path, "a", encoding="utf-8") as f:
        for start in range(0, len(jobs), cfg["batch_size"]):
            batch = jobs[start:start + cfg["batch_size"]]
            texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                   add_generation_prompt=True) for _, _, p in batch]
            inputs = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=cfg["max_new_tokens"], do_sample=False)
            answers = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for (user, j, _), answer in zip(batch, answers):
                preference, attributes = parse_answer(answer)
                f.write(json.dumps({"user_id": user, "window": j, "preference": preference, "attributes": attributes},
                                   ensure_ascii=False) + "\n")
            f.flush()
            if start % (50 * cfg["batch_size"]) == 0:
                print(f"  {start + len(batch)}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
