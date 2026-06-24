"""
MT preprocessing and normalization for Telugu-Gondi parallel data.

Applies (in order):
  1. Unicode NFC normalization
  2. Quote normalization       — smart/curly/exotic quotes → ASCII ' or "
  3. Whitespace normalization  — collapse runs of spaces/tabs/NBSP/zero-width to single space
  4. Punctuation spacing       — no space before , . ? ! ; :
                               — ensure space after , ; :
  5. Short sentence filter     — drop pairs where either side has < MIN_WORDS words
  6. Exact-duplicate filter    — deduplicate on (src, tgt) pair
  7. Length-ratio filter       — drop if char-length ratio src/tgt or tgt/src > MAX_LEN_RATIO

Usage:
    python preprocess.py                           # uses default INPUT / OUTPUT paths
    python preprocess.py input.tsv output.tsv      # custom paths
"""

import csv
import sys
import unicodedata
import re
import os

ROOT          = os.path.join(os.path.dirname(__file__), "..")
INPUT_PATH    = os.path.join(ROOT, "data/combined_train_raw.tsv")
OUTPUT_PATH   = os.path.join(ROOT, "data/combined_train_clean.tsv")
FIELDNAMES    = ["Source_Text", "Translated_Text"]

MIN_WORDS     = 3      # drop pairs where either side has fewer words
MAX_LEN_RATIO = 4.0    # drop if char-length ratio (long/short) > this


# ── quote normalization ──────────────────────────────────────────────────────
# Maps exotic/smart quote characters to plain ASCII equivalents.
# Ordered so longer/more-specific sequences are replaced first.
_QUOTE_MAP = [
    # double-quote variants → "
    ("“", '"'),   # " LEFT DOUBLE QUOTATION MARK
    ("”", '"'),   # " RIGHT DOUBLE QUOTATION MARK
    ("„", '"'),   # „ DOUBLE LOW-9 QUOTATION MARK
    ("‟", '"'),   # ‟ DOUBLE HIGH-REVERSED-9 QUOTATION MARK
    ("″", '"'),   # ″ DOUBLE PRIME
    ("‶", '"'),   # ‶ REVERSED DOUBLE PRIME
    ("«", '"'),   # « LEFT-POINTING DOUBLE ANGLE QUOTATION MARK
    ("»", '"'),   # » RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK
    # single-quote variants → '
    ("‘", "'"),   # ' LEFT SINGLE QUOTATION MARK
    ("’", "'"),   # ' RIGHT SINGLE QUOTATION MARK
    ("‚", "'"),   # ‚ SINGLE LOW-9 QUOTATION MARK
    ("‛", "'"),   # ‛ SINGLE HIGH-REVERSED-9 QUOTATION MARK
    ("′", "'"),   # ′ PRIME
    ("‵", "'"),   # ‵ REVERSED PRIME
    ("‹", "'"),   # ‹ SINGLE LEFT-POINTING ANGLE QUOTATION MARK
    ("›", "'"),   # › SINGLE RIGHT-POINTING ANGLE QUOTATION MARK
    ("`", "'"),   # ` GRAVE ACCENT (backtick used as quote)
]


_MULTI_DOUBLE_QUOTE = re.compile(r'"{2,}')
_MULTI_SINGLE_QUOTE = re.compile(r"'{2,}")


def normalize_quotes(text: str) -> str:
    for src, tgt in _QUOTE_MAP:
        if src in text:
            text = text.replace(src, tgt)
    # Collapse runs of repeated quotes produced by mixed/nested quote styles
    text = _MULTI_DOUBLE_QUOTE.sub('"', text)
    text = _MULTI_SINGLE_QUOTE.sub("'", text)
    return text


# ── whitespace / punctuation helpers ────────────────────────────────────────

# Matches any run of: space, tab, NBSP (U+00A0), zero-width space (U+200B),
# zero-width non-joiner (U+200C), zero-width joiner (U+200D), BOM (U+FEFF)
_MULTI_SPACE = re.compile(r"[ \t ​‌‍﻿]+")

# No space immediately before these punctuation marks
_NO_SPACE_BEFORE = re.compile(r"\s+([,\.?!;:])")

# Ensure one space after , ; : unless already followed by whitespace or end-of-string
_SPACE_AFTER = re.compile(r"([,;:])(?!\s|$)")


# ── main normalize ───────────────────────────────────────────────────────────

def normalize(text: str) -> str:
    # 1. Unicode NFC
    text = unicodedata.normalize("NFC", text)

    # 2. Quote normalization
    text = normalize_quotes(text)

    # 3. Collapse whitespace
    text = _MULTI_SPACE.sub(" ", text).strip()

    # 4. No space before punctuation
    text = _NO_SPACE_BEFORE.sub(r"\1", text)

    # 5. Space after , ; :
    text = _SPACE_AFTER.sub(r"\1 ", text)

    return text.strip()


# ── filters ──────────────────────────────────────────────────────────────────

def word_count(text: str) -> int:
    return len(text.split())


def length_ratio(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    if lb == 0:
        return float("inf")
    return max(la, lb) / min(la, lb)


# ── pipeline ─────────────────────────────────────────────────────────────────

def preprocess(input_path: str, output_path: str):
    counters = {
        "total":     0,
        "empty":     0,
        "short":     0,
        "len_ratio": 0,
        "duplicate": 0,
        "kept":      0,
    }

    seen = set()
    kept_rows = []

    with open(input_path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            counters["total"] += 1

            src = normalize(row.get("Source_Text", ""))
            tgt = normalize(row.get("Translated_Text", ""))

            if not src or not tgt:
                counters["empty"] += 1
                continue

            if word_count(src) < MIN_WORDS or word_count(tgt) < MIN_WORDS:
                counters["short"] += 1
                continue

            if length_ratio(src, tgt) > MAX_LEN_RATIO:
                counters["len_ratio"] += 1
                continue

            key = (src, tgt)
            if key in seen:
                counters["duplicate"] += 1
                continue
            seen.add(key)

            kept_rows.append({"Source_Text": src, "Translated_Text": tgt})
            counters["kept"] += 1

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        writer.writeheader()
        writer.writerows(kept_rows)

    print(f"Input  : {input_path}")
    print(f"Output : {output_path}\n")
    print(f"  Total read    : {counters['total']:>6,}")
    print(f"  Dropped empty : {counters['empty']:>6,}")
    print(f"  Dropped short : {counters['short']:>6,}  (< {MIN_WORDS} words)")
    print(f"  Dropped ratio : {counters['len_ratio']:>6,}  (ratio > {MAX_LEN_RATIO})")
    print(f"  Dropped dupes : {counters['duplicate']:>6,}")
    print(f"  ─────────────────────────")
    print(f"  Kept          : {counters['kept']:>6,}")


if __name__ == "__main__":
    inp = sys.argv[1] if len(sys.argv) > 1 else INPUT_PATH
    out = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_PATH
    preprocess(inp, out)
