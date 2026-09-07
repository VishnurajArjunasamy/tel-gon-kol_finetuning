#!/usr/bin/env python
# coding: utf-8
"""
Run the merged Telugu→Gondi model over pmindia-tel-split files 300–600.

Input  : Telugu-Gondi/Gondi_translation/source/pmindia-tel-split/
         pmindia_tel_src_{300..600}.txt   — one Telugu sentence per line
Output : nllb/adapters/<run>/inference_pmindia_300_600/
         pmindia_tel_src_NNN.tsv          — Source_Text <TAB> MT_Output

Decoding matches infer.py (beam 8, no_repeat_ngram_size 3) so these outputs are
comparable with the test-set predictions from that script.

Already-written output files are skipped, so the job can be re-run to resume.

Env overrides: CUDA_VISIBLE_DEVICES (default 0), FILE_START, FILE_END,
BATCH_SIZE (default 16), NUM_BEAMS (default 8).
"""

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import csv
import time
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ── config ───────────────────────────────────────────────────────────────────
HERE       = os.path.dirname(os.path.abspath(__file__))
ROOT       = os.path.join(HERE, "..")
MODEL_PATH = os.path.join(HERE, "adapters/nllb_telgon_20260707_210243/merged_full_model")
SRC_DIR    = os.path.join(ROOT, "Telugu-Gondi/Gondi_translation/source/pmindia-tel-split")

FILE_START = int(os.environ.get("FILE_START", 300))   # inclusive
FILE_END   = int(os.environ.get("FILE_END",   600))   # inclusive
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 32))    # lower this if VRAM is tight
NUM_BEAMS  = int(os.environ.get("NUM_BEAMS",  8))

SRC_LANG, TGT_LANG   = "tel_Telu", "wsg_Telu"
MAX_SRC_LENGTH       = 256
MAX_TGT_LENGTH       = 256

OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR",
    os.path.join(os.path.dirname(MODEL_PATH), f"inference_pmindia_{FILE_START}_{FILE_END}"),
)

# ── model ────────────────────────────────────────────────────────────────────
print("Loading tokenizer …")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.src_lang = SRC_LANG
wsg_token_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
print(f"  {TGT_LANG} token id: {wsg_token_id}")

print("Loading merged model …")
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_PATH, device_map={"": 0}, torch_dtype=torch.bfloat16,
)
model.config.forced_bos_token_id = wsg_token_id
model.eval()
print("Model ready.\n")


def translate_batch(sentences):
    tokenizer.src_lang = SRC_LANG
    inputs = tokenizer(
        sentences, return_tensors="pt", truncation=True,
        max_length=MAX_SRC_LENGTH, padding=True,
    ).to("cuda:0")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            forced_bos_token_id  = wsg_token_id,
            max_new_tokens       = MAX_TGT_LENGTH,
            num_beams            = NUM_BEAMS,
            no_repeat_ngram_size = 3,
            early_stopping       = True,
        )
    return tokenizer.batch_decode(out, skip_special_tokens=True)


def translate_all(sentences):
    """Length-sorted batching to cut padding waste; original order restored."""
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    hyps = [None] * len(sentences)
    for s in range(0, len(order), BATCH_SIZE):
        idx = order[s : s + BATCH_SIZE]
        for i, h in zip(idx, translate_batch([sentences[i] for i in idx])):
            hyps[i] = h
    return hyps


# ── run ──────────────────────────────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)

targets = []
missing = []
for n in range(FILE_START, FILE_END + 1):
    name = f"pmindia_tel_src_{n:03d}.txt"
    path = os.path.join(SRC_DIR, name)
    (targets if os.path.exists(path) else missing).append((n, name, path))

print(f"Files {FILE_START}–{FILE_END}: {len(targets)} found"
      + (f", {len(missing)} missing" if missing else ""))
if missing:
    print(f"  missing: {', '.join(m[1] for m in missing[:10])}")

done = skipped = total_sents = 0
t0 = time.time()

for n, name, path in tqdm(targets, desc="Files"):
    out_path = os.path.join(OUTPUT_DIR, f"pmindia_tel_src_{n:03d}.tsv")
    if os.path.exists(out_path):
        skipped += 1
        continue

    with open(path, encoding="utf-8") as f:
        sents = [ln.strip() for ln in f if ln.strip()]
    if not sents:
        continue

    hyps = translate_all(sents)

    tmp = out_path + ".part"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
        w.writerow(["Source_Text", "MT_Output"])
        w.writerows(zip(sents, hyps))
    os.replace(tmp, out_path)      # only a complete file ever appears

    done += 1
    total_sents += len(sents)

el = time.time() - t0
print(f"\nWrote {done} file(s), {total_sents:,} sentences in {el/60:.1f} min"
      + (f"  ({skipped} already present, skipped)" if skipped else ""))
print(f"Output → {os.path.relpath(OUTPUT_DIR, ROOT)}")
