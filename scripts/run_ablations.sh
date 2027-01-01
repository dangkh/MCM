#!/usr/bin/env bash
# Ablations of one dataset, after run_all.sh. Every variant gets its own LLM reranking run.
#   bash scripts/run_ablations.sh CDs
set -euo pipefail
cd "$(dirname "$0")/.."
D=${1:?dataset}; RUNS=""
# without one score, or without one preference scope (the scope also leaves the prompt)
for PART in relational semantic collaborative local global; do
  [ -f "outputs/$D/rerank_no_$PART/summary.json" ] || python -m mcm.rerank --dataset "$D" --drop $PART
  RUNS="$RUNS outputs/$D/rerank_no_$PART"
done
# the collaborative memory with one pooled group, or with random groups
for G in pooled random; do
  O=outputs/${D}_$G
  [ -f "$O/scores.npz" ] || python -m mcm.scorer --dataset "$D" --grouping $G --out "$O"
  [ -f "$O/rerank/summary.json" ] || python -m mcm.rerank --dataset "$D" --out "$O"
  RUNS="$RUNS $O/rerank"
done
python -m mcm.evaluate "outputs/$D/rerank" $RUNS
