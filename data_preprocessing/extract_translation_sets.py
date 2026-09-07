"""
Extract the Gondi and Kolami sentence pairs into one TSV per language.

Input  : Telugu-Gondi/Gondi_translation/Postedited/Tel_Gon_part1/*.txt
         Telugu-Gondi/Gondi_translation/Postedited/Tel_Gon_part2/*.txt
         Telugu-Gondi/Kolami_translation/Postedited/Telugu_Kolami_I_ID_*.txt
         Each line: Telugu <TAB> translation  (some files carry a header row)

Kolami's Postedited folder also holds a pmindia_tel_src_* corpus; it is
deliberately excluded.

Order  : files sorted by the numeric ID in their name (teIDX_N for Gondi,
         _ID_N_ for Kolami), part1 before part2, lines in file order.

Output : data/gondi_part1_part2.tsv
         data/kolami_telugu_kolami.tsv
         Columns: Source_Text, Translated_Text
"""

import csv
import os
import re

ROOT       = os.path.join(os.path.dirname(__file__), "..")
GONDI_DIR  = os.path.join(ROOT, "Telugu-Gondi/Gondi_translation/Postedited")
KOLAMI_DIR = os.path.join(ROOT, "Telugu-Gondi/Kolami_translation/Postedited")
OUTPUT_DIR = os.path.join(ROOT, "data")

GONDI_FOLDERS = ["Tel_Gon_part1", "Tel_Gon_part2"]

# ID position differs per corpus, so match it explicitly rather than
# falling back to "some number in the filename" (Kolami names end in _v1).
GONDI_ID  = re.compile(r"teIDX_(\d+)\.txt$")
KOLAMI_ID = re.compile(r"^Telugu_Kolami_I_ID_(\d+)_")

_SRC_COLS = {"source_text", "telugu", "telugu_sentence"}
_TGT_COLS = {"translated_text", "gondi", "gondi_sentence", "kolami",
             "kolami_sentence"}

_HAS_WORD = re.compile(r"\w")


def has_content(text: str) -> bool:
    return bool(_HAS_WORD.search(text))


# ── loaders ──────────────────────────────────────────────────────────────────

def load_file(fpath):
    rows = []
    with open(fpath, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            src, tgt = parts[0].strip(), parts[1].strip()
            if (src and tgt
                    and src.lower() not in _SRC_COLS
                    and tgt.lower() not in _TGT_COLS
                    and has_content(src) and has_content(tgt)):
                rows.append({"Source_Text": src, "Translated_Text": tgt})
    return rows


def files_by_id(folder, id_pattern):
    """Files whose name carries an ID, sorted by that ID. Others are reported."""
    matched, skipped = [], []
    for name in os.listdir(folder):
        if not name.endswith(".txt"):
            continue
        m = id_pattern.search(name)
        if m:
            matched.append((int(m.group(1)), os.path.join(folder, name)))
        else:
            skipped.append(name)
    matched.sort(key=lambda p: p[0])
    return [p for _, p in matched], skipped


def collect(folder, id_pattern, label):
    paths, skipped = files_by_id(folder, id_pattern)
    rows = []
    for path in paths:
        rows.extend(load_file(path))
    print(f"  {label}: {len(paths):,} files, {len(rows):,} pairs")
    if skipped:
        print(f"    excluded {len(skipped):,} file(s) not matching the ID "
              f"pattern, e.g. {sorted(skipped)[0]}")
    return rows


def write_tsv(rows, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Source_Text", "Translated_Text"], delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)


# ── run ──────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Gondi:")
gondi_rows = []
for folder in GONDI_FOLDERS:
    gondi_rows.extend(collect(os.path.join(GONDI_DIR, folder), GONDI_ID, folder))

print("Kolami:")
kolami_rows = collect(KOLAMI_DIR, KOLAMI_ID, "Telugu_Kolami_I_ID_*")

for label, rows, out_name in [
    ("Gondi",  gondi_rows,  "gondi_part1_part2.tsv"),
    ("Kolami", kolami_rows, "kolami_telugu_kolami.tsv"),
]:
    out_path = os.path.join(OUTPUT_DIR, out_name)
    write_tsv(rows, out_path)
    print(f"{label}: {len(rows):,} pairs → {os.path.relpath(out_path, ROOT)}")
