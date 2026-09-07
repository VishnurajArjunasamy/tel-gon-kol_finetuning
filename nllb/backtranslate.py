#!/usr/bin/env python
# coding: utf-8
"""
Backtranslate Gondi monolingual sentences → Telugu
using the exp1_bidir merged model (gon→tel direction).

Output: data/backtranslated/backtranslations.tsv
  columns: source_file  gondi  telugu
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"]   = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import csv
import glob
import torch
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MERGED_MODEL_PATH = "./adapters/nllb_telgon_exp1_bidir_20260802_154953/merged_full_model"

MONO_DIR   = "../Telugu-gondi-Datacollected/final_monolingual(3000) "
OUTPUT_TSV = "../data/backtranslated/backtranslations.tsv"

SRC_LANG = "wsg_Telu"   # Gondi  → source
TGT_LANG = "tel_Telu"   # Telugu → target

BATCH_SIZE     = 16
MAX_SRC_LENGTH = 256
MAX_TGT_LENGTH = 256

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
print("Loading tokenizer …")
tokenizer = AutoTokenizer.from_pretrained(MERGED_MODEL_PATH)
tokenizer.src_lang = SRC_LANG
tgt_token_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
print(f"  {SRC_LANG} → {TGT_LANG}  (forced_bos={tgt_token_id})")

print("Loading model …")
model = AutoModelForSeq2SeqLM.from_pretrained(
    MERGED_MODEL_PATH,
    device_map  = {"": 0},
    torch_dtype = torch.bfloat16,
)
model.config.forced_bos_token_id = tgt_token_id
model.eval()
print("Model ready.\n")

# ─────────────────────────────────────────────
# TRANSLATE
# ─────────────────────────────────────────────
def translate_batch(sentences: list[str]) -> list[str]:
    tokenizer.src_lang = SRC_LANG
    inputs = tokenizer(
        sentences,
        return_tensors = "pt",
        truncation     = True,
        max_length     = MAX_SRC_LENGTH,
        padding        = True,
    ).to("cuda:0")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id  = tgt_token_id,
            max_new_tokens       = MAX_TGT_LENGTH,
            num_beams            = 5,
            no_repeat_ngram_size = 3,
            early_stopping       = True,
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)

# ─────────────────────────────────────────────
# LOAD ALL MONOLINGUAL FILES
# ─────────────────────────────────────────────
txt_files = sorted(glob.glob(os.path.join(MONO_DIR, "*.txt")))
print(f"Found {len(txt_files)} files in {MONO_DIR}")

records = []   # (source_file, gondi_sentence)
for fpath in txt_files:
    fname = Path(fpath).name
    with open(fpath, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append((fname, line))

print(f"Total sentences: {len(records):,}\n")

# ─────────────────────────────────────────────
# BATCH TRANSLATE
# ─────────────────────────────────────────────
sentences   = [r[1] for r in records]
translations = []

for i in tqdm(range(0, len(sentences), BATCH_SIZE), desc="Translating"):
    translations.extend(translate_batch(sentences[i : i + BATCH_SIZE]))

# ─────────────────────────────────────────────
# SAVE OUTPUT
# ─────────────────────────────────────────────
os.makedirs(os.path.dirname(OUTPUT_TSV), exist_ok=True)
with open(OUTPUT_TSV, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(["source_file", "Gondi", "Telugu"])
    for (fname, gon), tel in zip(records, translations):
        writer.writerow([fname, gon, tel])

print(f"\nSaved {len(translations):,} backtranslations → {OUTPUT_TSV}")

# ─────────────────────────────────────────────
# SAMPLE
# ─────────────────────────────────────────────
print("\nSample (first 5):")
print("─" * 70)
for (fname, gon), tel in list(zip(records, translations))[:5]:
    print(f"  file : {fname}")
    print(f"  gondi: {gon}")
    print(f"  telug: {tel}")
    print()
