import os
import re
import csv
import random
import unicodedata

ROOT       = os.path.join(os.path.dirname(__file__), "..")
BASE_DIR   = os.path.join(ROOT, "Telugu-Gondi/Gondi_translation/Postedited")
OUTPUT_DIR = os.path.join(ROOT, "data/splits")

TEST_FOLDER = "Tel_Gon_part1"
TEST_SIZE   = 500
VAL_SIZE    = 500
SEED        = 42
MIN_WORDS   = 3
MAX_LEN_RATIO = 4.0

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── column name sets for header detection ────────────────────────────────────
_SRC_COLS = {"source_text", "telugu", "telugu_sentence"}
_TGT_COLS = {"translated_text", "gondi", "gondi_sentence"}

# ── content check ────────────────────────────────────────────────────────────
_HAS_WORD = re.compile(r"\w")

def has_content(text: str) -> bool:
    return bool(_HAS_WORD.search(text))

# ── normalization ────────────────────────────────────────────────────────────
_QUOTE_MAP = [
    ("“", '"'), ("”", '"'), ("„", '"'), ("‟", '"'),
    ("″", '"'), ("‶", '"'), ("«", '"'), ("»", '"'),
    ("‘", "'"), ("’", "'"), ("‚", "'"), ("‛", "'"),
    ("′", "'"), ("‵", "'"), ("‹", "'"), ("›", "'"),
    ("`",      "'"),
]

_MULTI_DOUBLE = re.compile(r'"{2,}')
_MULTI_SINGLE = re.compile(r"'{2,}")
_MULTI_SPACE  = re.compile(r"[ \t ​‌‍﻿]+")
_NO_SPACE_BEFORE = re.compile(r"\s+([,\.?!;:])")
_SPACE_AFTER     = re.compile(r"([,;:])(?!\s|$)")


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


def length_ratio(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    if lb == 0:
        return float("inf")
    return max(la, lb) / min(la, lb)


# ── file / folder loaders ────────────────────────────────────────────────────

def load_file(fpath):
    rows = []
    with open(fpath, encoding="utf-8") as f:
        first_line = f.readline()
        f.seek(0)

        fields  = [c.strip() for c in first_line.rstrip("\n").split("\t")]
        src_col = next((c for c in fields if c.lower() in _SRC_COLS), None)
        tgt_col = next((c for c in fields if c.lower() in _TGT_COLS), None)

        if src_col and tgt_col:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                src = row.get(src_col, "").strip()
                tgt = row.get(tgt_col, "").strip()
                if (src and tgt
                        and src.lower() not in _SRC_COLS
                        and tgt.lower() not in _TGT_COLS
                        and has_content(src) and has_content(tgt)):
                    rows.append({"Source_Text": src, "Translated_Text": tgt})
        else:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    src, tgt = parts[0].strip(), parts[1].strip()
                    if src and tgt and has_content(src) and has_content(tgt):
                        rows.append({"Source_Text": src, "Translated_Text": tgt})
    return rows


def load_folder(folder_path):
    files = sorted(
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.endswith(".txt")
    )
    rows = []
    for fpath in files:
        rows.extend(load_file(fpath))
    return rows


# ── load Tel_Gon_part1 and split ────────────────────────────────────────────

part1_rows = load_folder(os.path.join(BASE_DIR, TEST_FOLDER))
print(f"{TEST_FOLDER}: {len(part1_rows):,} sentence pairs loaded")

rng     = random.Random(SEED)
indices = list(range(len(part1_rows)))
rng.shuffle(indices)

test_rows  = [part1_rows[i] for i in indices[:TEST_SIZE]]
val_rows   = [part1_rows[i] for i in indices[TEST_SIZE:TEST_SIZE + VAL_SIZE]]
train_rows = [part1_rows[i] for i in indices[TEST_SIZE + VAL_SIZE:]]

print(f"  → test : {len(test_rows):,}  (random sample, seed={SEED})")
print(f"  → val  : {len(val_rows):,}  (random sample, seed={SEED})")
print(f"  → train: {len(train_rows):,}  (remainder)")

# ── remaining folders → train ────────────────────────────────────────────────

for folder in sorted(os.listdir(BASE_DIR)):
    if folder == TEST_FOLDER:
        continue
    folder_path = os.path.join(BASE_DIR, folder)
    if not os.path.isdir(folder_path):
        continue
    rows = load_folder(folder_path)
    train_rows.extend(rows)
    print(f"{folder}: {len(rows):,} pairs → train")

# ── scraped data → train ─────────────────────────────────────────────────────

scraped_path = os.path.join(ROOT, "data/tel_wsg_scraped_jun24.tsv")
scraped_rows = load_file(scraped_path)
train_rows.extend(scraped_rows)
print(f"tel_wsg_scraped_jun24.tsv: {len(scraped_rows):,} pairs → train")

print(f"\nTotal train (raw): {len(train_rows):,}")

# ── normalize all splits ─────────────────────────────────────────────────────

def normalize_rows(rows):
    out = []
    for r in rows:
        src = normalize(r["Source_Text"])
        tgt = normalize(r["Translated_Text"])
        if src and tgt and has_content(src) and has_content(tgt):
            out.append({"Source_Text": src, "Translated_Text": tgt})
    return out

test_rows  = normalize_rows(test_rows)
val_rows   = normalize_rows(val_rows)
train_rows = normalize_rows(train_rows)

# ── short-sentence stats (train) ─────────────────────────────────────────────

def short_stats(rows, label):
    short = [r for r in rows
             if len(r["Source_Text"].split()) < MIN_WORDS
             or len(r["Translated_Text"].split()) < MIN_WORDS]
    print(f"\nShort sentence stats ({label}, < {MIN_WORDS} words on either side):")
    print(f"  Total pairs : {len(rows):,}")
    print(f"  Short pairs : {len(short):,}  ({100*len(short)/max(len(rows),1):.1f}%)")
    buckets = {}
    for r in short:
        n = min(len(r["Source_Text"].split()), len(r["Translated_Text"].split()))
        buckets[n] = buckets.get(n, 0) + 1
    for n in sorted(buckets):
        print(f"    {n} word(s): {buckets[n]:,}")
    return len(short)

short_before = short_stats(train_rows, "train before chunking")

# ── chunk consecutive short pairs ────────────────────────────────────────────

CHUNK_SEP = "."

def chunk_short_pairs(rows):
    result = []
    buf_src, buf_tgt = [], []

    def flush():
        if not buf_src:
            return
        joined_src = (CHUNK_SEP + " ").join(buf_src)
        joined_tgt = (CHUNK_SEP + " ").join(buf_tgt)
        if (len(joined_src.split()) >= MIN_WORDS and
                len(joined_tgt.split()) >= MIN_WORDS):
            result.append({"Source_Text": joined_src, "Translated_Text": joined_tgt})
        buf_src.clear()
        buf_tgt.clear()

    for row in rows:
        src_ok = len(row["Source_Text"].split()) >= MIN_WORDS
        tgt_ok = len(row["Translated_Text"].split()) >= MIN_WORDS
        if src_ok and tgt_ok:
            flush()
            result.append(row)
        else:
            buf_src.append(row["Source_Text"])
            buf_tgt.append(row["Translated_Text"])
            if (len((CHUNK_SEP + " ").join(buf_src).split()) >= MIN_WORDS and
                    len((CHUNK_SEP + " ").join(buf_tgt).split()) >= MIN_WORDS):
                flush()
    flush()
    return result

train_rows  = chunk_short_pairs(train_rows)
short_after = short_stats(train_rows, "train after chunking")
print(f"\n  Short pairs removed/merged: {short_before - short_after:,}")

# ── length-ratio filter (train only) ─────────────────────────────────────────

before_ratio = len(train_rows)
train_rows = [r for r in train_rows
              if length_ratio(r["Source_Text"], r["Translated_Text"]) <= MAX_LEN_RATIO]
print(f"\nLength-ratio filter (> {MAX_LEN_RATIO}): dropped {before_ratio - len(train_rows):,}")

# ── deduplicate ───────────────────────────────────────────────────────────────

def dedup(rows):
    seen = set()
    out  = []
    for row in rows:
        key = (row["Source_Text"], row["Translated_Text"])
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out

test_rows = dedup(test_rows)
val_rows  = dedup(val_rows)

test_val_sources = {r["Source_Text"] for r in test_rows} | {r["Source_Text"] for r in val_rows}

train_before = len(train_rows)
train_rows   = dedup(train_rows)
train_rows   = [r for r in train_rows if r["Source_Text"] not in test_val_sources]

print(f"\nDeduplication:")
print(f"  test      : {len(test_rows):,}")
print(f"  validation: {len(val_rows):,}")
print(f"  train     : {train_before:,} → {len(train_rows):,}"
      f"  (-{train_before - len(train_rows):,} dupes/overlaps removed)")

# ── write splits ─────────────────────────────────────────────────────────────

fieldnames = ["Source_Text", "Translated_Text"]
splits = {"test": test_rows, "validation": val_rows, "train": train_rows}

for split_name, rows in splits.items():
    out_path = os.path.join(OUTPUT_DIR, f"{split_name}.tsv")
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{split_name}: {len(rows):,} rows → {out_path}")
