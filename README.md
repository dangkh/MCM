# MCM

Preference memories for sequential recommendation. A user's history is cut into windows of three items.
A language model describes the preference behind each window (local) and behind the whole history up to
that window (global). Three memories learned from all users' windows score the candidates, and a language
model reranks the ten best with the user's latest local and global preferences in the prompt.

| Score | What it uses | Code |
|---|---|---|
| Relational | how the next item relates to the window (attributes, or title embeddings for Books), compared with a random item | `mcm/relational.py` |
| Semantic | similarity between the preference text and the item, as a log ratio of next items to random items | `mcm/memory.py`, `SemanticScore` |
| Collaborative | K-means groups of similar preferences, and which item clusters users in each group chose next | `mcm/memory.py`, `CollaborativeMemory` |

The semantic and collaborative scores are computed for the local and the global preferences. The final
score is the plain sum. When a user is scored, that user's own windows are left out of the memories.

## Setup

Python 3.11 and one GPU with 16 GB or more.

```bash
pip install -r requirements.txt
python -m pytest tests          # CPU, no model download
```

The reported runs used torch 2.14.0, transformers 5.22.2, unsloth 2026.11.10 and bitsandbytes 0.50.2.

## Run

```bash
bash scripts/download_raw.sh CDs                # public metadata
python scripts/build_amazon_items.py CDs        # data/CDs/items.json
bash scripts/run_all.sh CDs                     # preferences, scorer, reranker, metrics
bash scripts/run_ablations.sh CDs               # without each score or scope; pooled and random groups
```

Datasets: `CDs`, `Video_Games`, `Books`, `Movies`, `Goodreads`. For the last two, use
`python scripts/build_movies_goodreads.py <dataset>` in the second step.

Single steps:

```bash
python -m mcm.preferences --dataset CDs --scope local     # --print-prompt shows the prompt
python -m mcm.scorer --dataset CDs                        # writes outputs/CDs/scores.npz
python -m mcm.scorer --dataset CDs --search --out outputs/CDs_search   # select K, M, alpha, soft again
python -m mcm.rerank --dataset CDs                        # --drop collaborative for an ablation
python -m mcm.evaluate outputs/CDs/rerank outputs/CDs/rerank_no_collaborative
```

`mcm.evaluate` prints N@1, N@3, N@5, R@3 and R@5, and a paired bootstrap of every run against the first.

## Data

Each `data/<dataset>/` contains ids only:

| File | Content |
|---|---|
| `user_sequences.json.gz` | train items, validation item and test item of 5000 users |
| `user_negatives.json.gz` | sampled validation and test negatives of these users |
| `users.json` | the 1000 evaluated users |
| `candidates.json` | their 20 candidates (test item and 19 negatives) in the order that was used |
| `item_cluster_ids.json.gz` | CDs, Video_Games, Books: the items on which the item clusters were fitted |

Titles, categories and descriptions are not redistributed. The scripts above rebuild them from the public
files of the McAuley Lab: Amazon Reviews 2023 metadata for CDs, Amazon 2018 for Video_Games, Books and
Movies, and the comics and graphic novels part of Goodreads. Check the terms of these sources before use.

`preferences/<dataset>/{local,global}.jsonl` holds the preferences generated with Qwen2.5-7B-Instruct, so
the scorer runs without generating them. Delete the folder to generate them again.

`python -m mcm.protocol --dataset <name>` makes `users.json` and `candidates.json` for a new dataset.
For CDs, Video_Games, Movies and Goodreads it gives exactly the released files. For Books it gives 994 of
the 1000 released users, so use the released files to compare with the numbers below.

## Configuration

`configs/default.yaml` has the shared settings and `configs/<dataset>.yaml` the selected values: K
preference groups, M item clusters, smoothing `alpha`, and soft or nearest-group assignment. `tau` (the
temperature of the soft assignment) and the seed are shared. K, M, `alpha` and the assignment were selected
on validation windows, never on test items.

## Results

1000 users per dataset, 20 candidates. All methods rank the same candidates in the same order with
Qwen2.5-7B-Instruct. MCM is the full method (scorer and LLM reranking), run with this code, the released
preferences and the settings in `configs/` on one RTX A5500.

| Dataset | Method | N@1 | N@3 | N@5 | R@3 | R@5 |
|---|---|---|---|---|---|---|
| CDs | LLMRank | .208 | .332 | .377 | .425 | .533 |
| | i2Agent | .211 | .336 | .396 | .428 | .575 |
| | **MCM** | **.322** | **.456** | **.507** | **.553** | **.678** |
| Video_Games | LLMRank | .170 | .262 | .308 | .331 | .442 |
| | i2Agent | .141 | .279 | .329 | .381 | .504 |
| | **MCM** | **.327** | **.470** | **.517** | **.573** | **.687** |
| Books | LLMRank | .169 | .234 | .274 | .282 | .382 |
| | i2Agent | .125 | .260 | .305 | .357 | .465 |
| | **MCM** | **.287** | **.415** | **.456** | **.508** | **.608** |
| Movies | LLMRank | .158 | .254 | .300 | .326 | .437 |
| | i2Agent | .106 | .245 | .300 | .345 | .480 |
| | **MCM** | **.238** | **.346** | **.391** | **.423** | **.533** |
| Goodreads | LLMRank | .221 | .332 | .375 | .410 | .515 |
| | i2Agent | .144 | .296 | .349 | .406 | .534 |
| | **MCM** | **.423** | **.535** | **.572** | **.616** | **.706** |

MCM is better than both baselines on every metric and dataset (paired bootstrap over users, p < .05). The
baselines are our own runs of these methods; their code is not part of this repository.

Reruns are not always identical. Small differences in the computed embeddings change the K-means groups.
Between two runs of the same code, N@1 can differ by up to about .02.
`--search` is affected too: the best settings are close on validation, so it can select others than those
in `configs/`. Compare methods within one run, with the paired bootstrap of `mcm.evaluate`.
