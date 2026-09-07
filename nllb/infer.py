#!/usr/bin/env python
# coding: utf-8

import os
os.environ["CUDA_VISIBLE_DEVICES"]   = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import csv
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MERGED_MODEL_PATH = "./adapters/nllb_telgon_exp2_synth_all_20260804_201845/merged_full_model"

# Direction: "tel_gon" | "gon_tel" | "tel_kol" | "kol_tel"
DIRECTION = "gon_tel"

# Test file — columns swapped automatically for reverse directions
TEST_TSV = "../data/splits/test.tsv"
# test.tsv: Source_Text=Telugu, Translated_Text=Gondi
# tel→gon / tel→kol : src=Source_Text  ref=Translated_Text
# gon→tel / kol→tel : src=Translated_Text ref=Source_Text
_TEL_FIRST = DIRECTION.startswith("tel_")
SRC_COL = "Source_Text"     if _TEL_FIRST else "Translated_Text"
TGT_COL = "Translated_Text" if _TEL_FIRST else "Source_Text"

BATCH_SIZE     = 16
MAX_SRC_LENGTH = 256
MAX_TGT_LENGTH = 256

# Language tokens — must match what train.py used
_LANG_MAP = {
    "tel": "tel_Telu",
    "gon": "wsg_Telu",
    "kol": "kol_Telu",
}
_DIRECTION_LANGS = {
    "tel_gon": ("tel", "gon"),
    "gon_tel": ("gon", "tel"),
    "tel_kol": ("tel", "kol"),
    "kol_tel": ("kol", "tel"),
}

src_key, tgt_key = _DIRECTION_LANGS[DIRECTION]
SRC_LANG = _LANG_MAP[src_key]
TGT_LANG = _LANG_MAP[tgt_key]

OUTPUT_DIR = os.path.join(
    os.path.dirname(MERGED_MODEL_PATH),
    f"inference_{DIRECTION}",
)

# ─────────────────────────────────────────────
# LOAD TOKENIZER + MODEL
# ─────────────────────────────────────────────
print(f"Direction : {SRC_LANG} → {TGT_LANG}")
print("Loading tokenizer …")
tokenizer = AutoTokenizer.from_pretrained(MERGED_MODEL_PATH)
tokenizer.src_lang = SRC_LANG

tgt_token_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
src_token_id = tokenizer.convert_tokens_to_ids(SRC_LANG)
print(f"  src token id : {src_token_id}")
print(f"  tgt token id : {tgt_token_id}")

print("\nLoading merged model …")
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
def translate_batch(sentences: list) -> list:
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
            num_beams            = 10,
            no_repeat_ngram_size = 3,
            early_stopping       = True,
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)

# ─────────────────────────────────────────────
# LOAD TEST SET
# ─────────────────────────────────────────────
print(f"Loading test set: {TEST_TSV}")
test_rows = []
with open(TEST_TSV, encoding="utf-8") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        src = row[SRC_COL].strip()
        tgt = row[TGT_COL].strip()
        if src and tgt:
            test_rows.append({"src": src, "ref": tgt})
print(f"  {len(test_rows):,} sentence pairs\n")

# ─────────────────────────────────────────────
# SAMPLE — first 5
# ─────────────────────────────────────────────
print("─" * 60)
print(f"Sample — first 5  ({SRC_LANG} → {TGT_LANG})")
print("─" * 60)
for i, row in enumerate(test_rows[:5]):
    hyp = translate_batch([row["src"]])[0]
    print(f"\n[{i+1}]  src : {row['src']}")
    print(f"     hyp : {hyp}")
    print(f"     ref : {row['ref']}")

# ─────────────────────────────────────────────
# FULL INFERENCE
# ─────────────────────────────────────────────
print(f"\n{'─'*60}")
print(f"Full inference  (batch={BATCH_SIZE}) …")
print("─" * 60)

sources    = [r["src"] for r in test_rows]
references = [r["ref"] for r in test_rows]
hypotheses = []

for i in tqdm(range(0, len(sources), BATCH_SIZE), desc="Translating"):
    hypotheses.extend(translate_batch(sources[i : i + BATCH_SIZE]))

print(f"\n  Translated {len(hypotheses):,} sentences.")

# ─────────────────────────────────────────────
# SAVE PREDICTIONS
# ─────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)
pred_path = os.path.join(OUTPUT_DIR, "predictions.jsonl")
with open(pred_path, "w", encoding="utf-8") as f:
    for src, ref, hyp in zip(sources, references, hypotheses):
        f.write(json.dumps({"source": src, "reference": ref, "hypothesis": hyp},
                            ensure_ascii=False) + "\n")
print(f"  Predictions → {pred_path}")

# ─────────────────────────────────────────────
# SCORES
# ─────────────────────────────────────────────
try:
    import sacrebleu
    chrf = sacrebleu.corpus_chrf(hypotheses, [references], word_order=2)
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    print(f"\n{'─'*60}")
    print(f"  chrF++ : {chrf.score:.2f}")
    print(f"  BLEU   : {bleu.score:.2f}")
    print("─" * 60)
    scores_path = os.path.join(OUTPUT_DIR, "scores.json")
    with open(scores_path, "w") as f:
        json.dump({"direction": DIRECTION,
                   "chrF++": round(chrf.score, 4),
                   "BLEU":   round(bleu.score, 4)}, f, indent=2)
    print(f"  Scores → {scores_path}")
except ImportError:
    print("\n  sacrebleu not installed — run: pip install sacrebleu")
