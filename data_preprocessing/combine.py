"""
Combine Telugu-Gondi training data from multiple sources into one TSV.

Sources:
  - Postedited train split  : Telugu-Gondi/Gondi_translation/splits/train.tsv
                              (Source_Text, Translated_Text)
  - Scraped sentences       : data/tel_wsg_scraped_jun24.tsv
                              (Telugu_Sentence, Gondi_Sentence)

Output: data/combined_train_raw.tsv  (Source_Text, Translated_Text)
Run preprocess.py on the output to clean and filter.
"""

import csv
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")

SOURCES = [
    {
        "path":    os.path.join(ROOT, "data/splits/train.tsv"),
        "src_col": "Source_Text",
        "tgt_col": "Translated_Text",
        "label":   "postedited",
    },
    {
        "path":    os.path.join(ROOT, "data/tel_wsg_scraped_jun24.tsv"),
        "src_col": "Telugu_Sentence",
        "tgt_col": "Gondi_Sentence",
        "label":   "scraped",
    },
]

OUTPUT_PATH = os.path.join(ROOT, "data/combined_train_raw.tsv")
FIELDNAMES  = ["Source_Text", "Translated_Text"]


def load_source(path, src_col, tgt_col, label):
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            src = row.get(src_col, "").strip()
            tgt = row.get(tgt_col, "").strip()
            if src and tgt:
                rows.append({"Source_Text": src, "Translated_Text": tgt})
    print(f"  [{label}] {len(rows):,} pairs  ←  {path}")
    return rows


all_rows = []
for source in SOURCES:
    all_rows.extend(load_source(**source))

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
with open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
    writer.writeheader()
    writer.writerows(all_rows)

print(f"\nCombined: {len(all_rows):,} pairs → {OUTPUT_PATH}")
