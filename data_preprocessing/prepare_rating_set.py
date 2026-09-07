"""
Prepare the human-rated MT evaluation set for inference.

Input  : data/Telugu_Gondi_Rating_Mt - ModelV1.tsv
         Columns: Telugu, Gondi_Prediction, Rating, Score, Category, Description

Steps:
  1. Strip zero-width characters (U+200B/C/D) from Telugu source — these are
     OCR/encoding noise that break conjunct letterforms.
  2. Check each Telugu sentence against all train splits and report overlaps.
  3. Output clean TSV in test.tsv format (Source_Text, Translated_Text)
     where Translated_Text = Gondi_Prediction (V1 model output, used as reference).

Output : data/rating_inference_set.tsv
"""

import csv
import os
import re

ROOT       = os.path.join(os.path.dirname(__file__), "..")
INPUT_PATH = os.path.join(ROOT, "data/Telugu_Gondi_Rating_Mt - ModelV1.tsv")
OUTPUT_PATH = os.path.join(ROOT, "data/rating_inference_set.tsv")

TRAIN_SOURCES = [
    os.path.join(ROOT, "data/splits/train.tsv"),
    os.path.join(ROOT, "data/combined_train_raw.tsv"),
    os.path.join(ROOT, "data/combined_train_clean.tsv"),
]

# Zero-width characters to strip from Telugu source text
# U+200B zero-width space, U+200C ZWNJ, U+200D ZWJ, U+FEFF BOM
_ZERO_WIDTH = re.compile(r"[​‌‍﻿]")


def strip_zero_width(text: str) -> str:
    return _ZERO_WIDTH.sub("", text).strip()


# ── Load train source sentences ──────────────────────────────────────────────

def load_train_sources() -> set:
    seen = set()
    for path in TRAIN_SOURCES:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            src_col = next(
                (c for c in (reader.fieldnames or [])
                 if c.lower() in {"source_text", "telugu", "telugu_sentence"}),
                None,
            )
            if src_col is None:
                continue
            for row in reader:
                val = strip_zero_width(row.get(src_col, ""))
                if val:
                    seen.add(val)
        print(f"  Loaded {len(seen):,} unique train sources from {os.path.basename(path)}")
    return seen


# ── Main ─────────────────────────────────────────────────────────────────────

print("Loading train source sentences …")
train_sources = load_train_sources()
print(f"  Total unique train sentences: {len(train_sources):,}\n")

rows_out = []
in_train = []
not_in_train = []

with open(INPUT_PATH, encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for i, row in enumerate(reader, 1):
        src = strip_zero_width(row.get("Telugu", ""))
        tgt = row.get("Gondi_Prediction", "").strip()

        if not src or not tgt:
            continue

        overlap = src in train_sources
        entry = {
            "Source_Text":    src,
            "Translated_Text": tgt,
            "Score":          row.get("Score", "").strip(),
            "Category":       row.get("Category", "").strip(),
            "in_train":       overlap,
        }

        if overlap:
            in_train.append(entry)
        else:
            not_in_train.append(entry)

        rows_out.append(entry)

# ── Report ───────────────────────────────────────────────────────────────────

total = len(rows_out)
print(f"Rating set: {total} sentences")
print(f"  In train set    : {len(in_train):>4}  ({100*len(in_train)/total:.1f}%)")
print(f"  Not in train set: {len(not_in_train):>4}  ({100*len(not_in_train)/total:.1f}%)\n")

if in_train:
    print("Sentences found in train set:")
    for e in in_train:
        print(f"  [{e['Category']} / Score {e['Score']}] {e['Source_Text'][:80]}")
    print()

# ── Write output ─────────────────────────────────────────────────────────────

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
with open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["Source_Text", "Translated_Text", "Score", "Category"],
        delimiter="\t",
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerows(rows_out)

print(f"Written {len(rows_out)} rows → {OUTPUT_PATH}")
print("Ready for inference — point infer.py TEST_TSV to this file.")
