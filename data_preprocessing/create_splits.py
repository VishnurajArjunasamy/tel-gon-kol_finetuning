import os
import re
import csv

ROOT       = os.path.join(os.path.dirname(__file__), "..")
BASE_DIR   = os.path.join(ROOT, "Telugu-Gondi/Gondi_translation/Postedited")
OUTPUT_DIR = os.path.join(ROOT, "data/posteditme_splits")

os.makedirs(OUTPUT_DIR, exist_ok=True)

splits = {"test": [], "validation": [], "train": []}

FIRST_FOLDER = sorted(
    d for d in os.listdir(BASE_DIR)
    if os.path.isdir(os.path.join(BASE_DIR, d))
)[0]

print(f"Fixed test/val source: {FIRST_FOLDER}\n")

for folder in sorted(os.listdir(BASE_DIR)):
    folder_path = os.path.join(BASE_DIR, folder)
    if not os.path.isdir(folder_path):
        continue

    files = []
    for fname in os.listdir(folder_path):
        match = re.search(r"teIDX_(\d+)\.txt$", fname)
        if match:
            files.append((int(match.group(1)), os.path.join(folder_path, fname)))

    files.sort(key=lambda x: x[0])

    for idx, fpath in files:
        with open(fpath, encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            rows = list(reader)

        if folder == FIRST_FOLDER and idx <= 4:
            split = "test"
        elif folder == FIRST_FOLDER and idx <= 9:
            split = "validation"
        else:
            split = "train"

        splits[split].extend(rows)
        print(f"  [{split}] {folder}/teIDX_{idx} — {len(rows)} rows")

fieldnames = ["Source_Text", "Translated_Text"]

for split_name, rows in splits.items():
    out_path = os.path.join(OUTPUT_DIR, f"{split_name}.tsv")
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{split_name}: {len(rows)} rows → {out_path}")
