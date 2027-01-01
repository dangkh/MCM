#!/usr/bin/env bash
# The whole pipeline for one dataset. Needs data/<dataset>/items.json (README, section "Data") and one GPU.
#   bash scripts/run_all.sh CDs
# Steps whose output exists are skipped. The released preferences are in preferences/, so step 1 normally
# does nothing; delete preferences/<dataset> to generate them again.
set -euo pipefail
cd "$(dirname "$0")/.."
D=${1:?dataset}
for SCOPE in local global; do python -m mcm.preferences --dataset "$D" --scope $SCOPE; done
[ -f "outputs/$D/scores.npz" ] || python -m mcm.scorer --dataset "$D"
[ -f "outputs/$D/rerank/summary.json" ] || python -m mcm.rerank --dataset "$D"
python -m mcm.evaluate "outputs/$D/rerank"
