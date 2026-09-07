#!/usr/bin/env python
# coding: utf-8
"""
Create train / validation / test splits for Kolami data.

Source : data/kolami_telugu_kolami.tsv
Output : data/kolami_splits/{train,validation,test}.tsv

Processing pipeline (same as create_splits.py):
  1. Load & content-filter
  2. Normalize (NFC, quotes, whitespace, punctuation spacing)
  3. Deduplicate exact (src, tgt) pairs
  4. Random split  →  test 500 / val 500 / train remainder
  5. Cross-split source scrub (remove train rows whose source is in test/val)
"""

import csv
import os
import random
import re
import unicodedata

# ── config ───────────────────────────────────────────────────────────────────

ROOT      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INPUT_TSV = os.path.join(ROOT, "data", "kolami_telugu_kolami.tsv")
OUT_DIR   = os.path.join(ROOT, "data", "kolami_splits")

TEST_SIZE = 500
VAL_SIZE  = 500
SEED      = 42

# ── normalization (mirrors create_splits.py) ──────────────────────────────────

_QUOTE_MAP = [
    ("“", '"'), ("”", '"'), ("„", '"'), ("‟", '"'),
    ("″", '"'), ("‶", '"'), ("«", '"'), ("»", '"'),
    ("‘", "'"), ("’", "'"), ("‚", "'"), ("‛", "'"),
    ("′", "'"), ("‵", "'"), ("‹", "'"), ("›", "'"),
    ("`",      "'"),
]
_MULTI_DOUBLE    = re.compile(r'"{2,}')
_MULTI_SINGLE    = re.compile(r"'{2,}")
_MULTI_SPACE     = re.compile(r"[ \t ​‌‍﻿]+")
_NO_SPACE_BEFORE = re.compile(r"\s+([,\.?!;:])")
_SPACE_AFTER     = re.compile(r"([,;:])(?!\s|$)")
_HAS_WORD        = re.compile(r"\w")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    for src, tgt in _QUOTE_MAP:
        if src in text:
            text = text.replace(src, tgt)
    text = _MULTI_DOUBLE.sub('"', text)
    text = _MULTI_SINGLE.sub("'", text)
    text = _MULTI_SPACE.sub(" ", text).strip()
    text = _NO_SPACE_BEFORE.sub(r"\1", text)
    text = _SPACE_AFTER.sub(r"\1 ", text)
    return text.strip()


def has_content(text: str) -> bool:
    return bool(_HAS_WORD.search(text))

# ── load ─────────────────────────────────────────────────────────────────────

raw = []
with open(INPUT_TSV, encoding="utf-8") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        src = row["Source_Text"].strip()
        tgt = row["Translated_Text"].strip()
        if src and tgt and has_content(src) and has_content(tgt):
            raw.append({"Source_Text": src, "Translated_Text": tgt})

print(f"Loaded            : {len(raw):,} pairs")

# ── normalize ────────────────────────────────────────────────────────────────

normed = []
for r in raw:
    src = normalize(r["Source_Text"])
    tgt = normalize(r["Translated_Text"])
    if src and tgt and has_content(src) and has_content(tgt):
        normed.append({"Source_Text": src, "Translated_Text": tgt})

print(f"After normalize   : {len(normed):,} pairs  (dropped {len(raw)-len(normed)})")

# ── deduplicate exact (src, tgt) ─────────────────────────────────────────────

seen   = set()
deduped = []
for r in normed:
    key = (r["Source_Text"], r["Translated_Text"])
    if key not in seen:
        seen.add(key)
        deduped.append(r)

print(f"After dedup       : {len(deduped):,} pairs  (dropped {len(normed)-len(deduped)} exact dupes)")

# ── random split ─────────────────────────────────────────────────────────────

rng     = random.Random(SEED)
indices = list(range(len(deduped)))
rng.shuffle(indices)

test_rows  = [deduped[i] for i in indices[:TEST_SIZE]]
val_rows   = [deduped[i] for i in indices[TEST_SIZE:TEST_SIZE + VAL_SIZE]]
train_rows = [deduped[i] for i in indices[TEST_SIZE + VAL_SIZE:]]

print(f"\nInitial split (seed={SEED}):")
print(f"  test  : {len(test_rows):,}")
print(f"  val   : {len(val_rows):,}")
print(f"  train : {len(train_rows):,}")

# ── cross-split source scrub ─────────────────────────────────────────────────
# Remove train rows whose source also appears in test or val

held_sources = {r["Source_Text"] for r in test_rows} | {r["Source_Text"] for r in val_rows}
train_before = len(train_rows)
train_rows   = [r for r in train_rows if r["Source_Text"] not in held_sources]

print(f"\nCross-split source scrub:")
print(f"  dropped from train : {train_before - len(train_rows)}")
print(f"  final train        : {len(train_rows):,}")

# ── save ─────────────────────────────────────────────────────────────────────

os.makedirs(OUT_DIR, exist_ok=True)

def save_tsv(rows, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Source_Text", "Translated_Text"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

save_tsv(test_rows,  os.path.join(OUT_DIR, "test.tsv"))
save_tsv(val_rows,   os.path.join(OUT_DIR, "validation.tsv"))
save_tsv(train_rows, os.path.join(OUT_DIR, "train.tsv"))

print(f"\nSaved to {OUT_DIR}/")
print(f"  test.tsv       : {len(test_rows):,}")
print(f"  validation.tsv : {len(val_rows):,}")
print(f"  train.tsv      : {len(train_rows):,}")
