#!/usr/bin/env bash
# Download the public raw files of one dataset to data/<dataset>/raw (UCSD / McAuley Lab).
#   bash scripts/download_raw.sh CDs|Video_Games|Books|Movies|Goodreads
set -euo pipefail
cd "$(dirname "$0")/.."
D=${1:?dataset}; AMAZON=https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2
GOODREADS=https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads
case $D in
  Video_Games|Books) FILES="$AMAZON/metaFiles2/meta_$D.json.gz" ;;
  CDs) FILES="https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_CDs_and_Vinyl.jsonl.gz" ;;
  Movies) FILES="$AMAZON/categoryFilesSmall/Movies_and_TV_5.json.gz $AMAZON/metaFiles2/meta_Movies_and_TV.json.gz" ;;
  Goodreads) FILES="$GOODREADS/byGenre/goodreads_interactions_comics_graphic.json.gz
                    $GOODREADS/byGenre/goodreads_books_comics_graphic.json.gz
                    $GOODREADS/goodreads_book_genres_initial.json.gz" ;;
  *) echo "unknown dataset $D" >&2; exit 1 ;;
esac
mkdir -p "data/$D/raw"
for URL in $FILES; do
  OUT="data/$D/raw/$(basename "$URL")"
  [ -s "$OUT" ] || { curl -fL --retry 4 -o "$OUT.part" "$URL"; mv "$OUT.part" "$OUT"; }
done
