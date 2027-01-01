"""LLM reranking of the scorer's top candidates (one call per user, greedy decoding).

    python -m mcm.rerank --dataset CDs
    python -m mcm.rerank --dataset CDs --drop collaborative     # ablations, see --help

The prompt shows the user's history, the latest local and global preferences and the shortlist, best
first. Scores are never shown. Candidates the LLM leaves out follow in the scorer's order.
Needs <out>/scores.npz from mcm.scorer. Writes rankings.jsonl and summary.json to <out>/rerank.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from mcm.config import ROOT
from mcm.data import Dataset, display_item, write_json
from mcm.evaluate import METRICS, format_row, per_user_metrics, rank_by_score
from mcm.preferences import SCOPES, load_preferences
from mcm.prompts import SYSTEM_PROMPT, parse_ranking, rerank_prompt
from mcm.scorer import TERMS, combine

# What each ablation leaves out of the score. "local" and "global" also leave the prompt.
DROP = {"relational": ("relational",),
        "semantic": ("semantic_local", "semantic_global"),
        "collaborative": ("collaborative_local", "collaborative_global"),
        "local": ("semantic_local", "collaborative_local"),
        "global": ("semantic_global", "collaborative_global")}


def latest_preferences(dataset: str, scope: str, root: Path = None) -> Dict[str, dict]:
    latest: Dict[str, dict] = {}
    for (user, j), row in load_preferences(dataset, scope, root).items():
        if user not in latest or j > latest[user]["window"]:
            latest[user] = row
    return latest


class Reranker:
    def __init__(self, model_name: str, cfg: dict, seed: int):
        from unsloth import FastLanguageModel  # import before transformers
        from unsloth.chat_templates import get_chat_template
        import torch

        torch.manual_seed(seed)
        self.torch, self.cfg = torch, cfg
        self.model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name, max_seq_length=cfg["max_seq_length"], load_in_4bit=cfg["load_in_4bit"])
        self.tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        FastLanguageModel.for_inference(self.model)
        self.model.eval()

    def generate(self, prompts: List[str]) -> List[str]:
        cfg, answers = self.cfg, []
        for start in range(0, len(prompts), cfg["batch_size"]):
            texts = [self.tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True) for p in prompts[start:start + cfg["batch_size"]]]
            batch = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, add_special_tokens=False,
                                   max_length=cfg["max_seq_length"] - cfg["max_new_tokens"]).to(self.model.device)
            with self.torch.inference_mode():
                output = self.model.generate(**batch, max_new_tokens=cfg["max_new_tokens"], do_sample=False, use_cache=True,
                                             pad_token_id=self.tokenizer.pad_token_id,
                                             eos_token_id=self.tokenizer.eos_token_id)
            answers += self.tokenizer.batch_decode(output[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
            if start % (25 * cfg["batch_size"]) == 0:
                print(f"  {len(answers)}/{len(prompts)}", flush=True)
        return answers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--drop", choices=sorted(DROP), help="ablation: leave this part out")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--preference-root", type=Path)
    parser.add_argument("--out", type=Path, help="directory with scores.npz; default: outputs/<dataset>")
    parser.add_argument("--print-prompt", action="store_true", help="print the first prompt and stop")
    args = parser.parse_args()
    data, out = Dataset(args.dataset, args.data_root), args.out or ROOT / "outputs" / args.dataset
    cfg, run = data.cfg["rerank"], out / ("rerank" if not args.drop else f"rerank_no_{args.drop}")
    with np.load(out / "scores.npz") as z:
        if z["users"].tolist() != data.users:
            raise SystemExit(f"{out / 'scores.npz'} was made for other users")
        scores = combine({t: z[t] for t in TERMS if t not in DROP.get(args.drop, ())})
    scopes = [s for s in SCOPES if s != args.drop]
    latest = {s: latest_preferences(data.name, s, args.preference_root) for s in scopes}

    shortlists, prompts = [], []
    for user, s in zip(data.users, scores):
        shortlist = rank_by_score(s)[:cfg["top_n"]]
        history = [display_item(data.items, x) for x in data.train(user)[-data.cfg["history_size"]:]]
        candidates = [display_item(data.items, data.candidates[user][i]) for i in shortlist]
        shortlists.append(shortlist)
        prompts.append(rerank_prompt(history, candidates, {scope: latest[scope].get(user) for scope in scopes}))
    if args.print_prompt:
        print(prompts[0])
        return

    answers = Reranker(data.cfg["models"]["reranker"], cfg, data.cfg["seed"]).generate(prompts)
    run.mkdir(parents=True, exist_ok=True)
    ranks, scorer_ranks, complete = [], [], 0
    with open(run / "rankings.jsonl", "w", encoding="utf-8") as f:
        for user, s, shortlist, answer in zip(data.users, scores, shortlists, answers):
            order = parse_ranking(answer, len(shortlist))
            complete += len(order) == len(shortlist)
            head = [shortlist[i] for i in order]
            ranking = head + [i for i in rank_by_score(s) if i not in head]
            target = data.candidates[user].index(data.target[user])
            ranks.append(ranking.index(target) + 1)
            scorer_ranks.append(rank_by_score(s).index(target) + 1)
            f.write(json.dumps({"user_id": user, "target": data.target[user], "target_rank": ranks[-1],
                                "ranking": [data.candidates[user][i] for i in ranking], "answer": answer},
                               ensure_ascii=False) + "\n")
    before, after = per_user_metrics(scorer_ranks), per_user_metrics(ranks)
    write_json(run / "summary.json", {
        "dataset": data.name, "drop": args.drop, "users": len(ranks), "complete_answers": complete / len(ranks),
        "scorer": dict(zip(METRICS, before.mean(0))), "reranked": dict(zip(METRICS, after.mean(0)))}, indent=2)
    print(f"{len(ranks)} users, {complete / len(ranks):.1%} complete answers".ljust(33) + " " + " ".join(f"{m:5s}" for m in METRICS))
    print(format_row("scorer", before))
    print(format_row("after LLM reranking", after, before))


if __name__ == "__main__":
    main()
