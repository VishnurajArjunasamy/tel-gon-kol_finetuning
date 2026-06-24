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
# 1. CONFIG
# Update MERGED_MODEL_PATH to point to the merged_full_model folder
# produced by train.py section 14. The tokenizer and Gondi embedding
# are already baked into that checkpoint — no PeftModel needed.
# ─────────────────────────────────────────────
MERGED_MODEL_PATH = "./adapters/nllb_telgon_human_data_june23/merged_full_model"
TEST_TSV          = "../data/posteditme_splits/test.tsv"
OUTPUT_DIR        = os.path.join(os.path.dirname(MERGED_MODEL_PATH), "inference")

SRC_COL        = "Source_Text"
TGT_COL        = "Translated_Text"
SRC_LANG       = "tel_Telu"
TGT_LANG       = "wsg_Telu"
MAX_SRC_LENGTH = 256
MAX_TGT_LENGTH = 256
BATCH_SIZE     = 16

# ─────────────────────────────────────────────
# 2. LOAD TOKENIZER
# Tokenizer saved alongside the merged model already has wsg_Telu token.
# ─────────────────────────────────────────────
print("Loading tokenizer …")
tokenizer = AutoTokenizer.from_pretrained(MERGED_MODEL_PATH)
tokenizer.src_lang = SRC_LANG

wsg_token_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
tel_token_id = tokenizer.convert_tokens_to_ids(SRC_LANG)
print(f"  wsg_Telu token id : {wsg_token_id}")
print(f"  tel_Telu token id : {tel_token_id}")

# ─────────────────────────────────────────────
# 3. LOAD MERGED FULL MODEL
# LoRA weights are already merged; Gondi embedding is already applied.
# ─────────────────────────────────────────────
print("\nLoading merged model …")
model = AutoModelForSeq2SeqLM.from_pretrained(
    MERGED_MODEL_PATH,
    device_map  = {"": 0},
    torch_dtype = torch.bfloat16,
)
model.config.forced_bos_token_id = wsg_token_id
model.eval()
print("Model loaded and ready.\n")

# ─────────────────────────────────────────────
# 4. TRANSLATE HELPERS
# ─────────────────────────────────────────────
def translate(src: str, max_new_tokens: int = MAX_TGT_LENGTH) -> str:
    return translate_batch([src], max_new_tokens=max_new_tokens)[0]


def translate_batch(sentences: list, max_new_tokens: int = MAX_TGT_LENGTH) -> list:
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
            forced_bos_token_id  = wsg_token_id,
            max_new_tokens       = max_new_tokens,
            num_beams            = 10,
            no_repeat_ngram_size = 3,
            early_stopping       = True,
        )

    return tokenizer.batch_decode(outputs, skip_special_tokens=True)

# ─────────────────────────────────────────────
# 5. LOAD TEST SET
# ─────────────────────────────────────────────
print("Loading test set …")
test_rows = []
with open(TEST_TSV, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        src = row[SRC_COL].strip()
        tgt = row[TGT_COL].strip()
        if src and tgt:
            test_rows.append({"src": src, "ref": tgt})

print(f"  Test set: {len(test_rows):,} sentences\n")

# ─────────────────────────────────────────────
# 6. SAMPLE INFERENCE — first 5
# ─────────────────────────────────────────────
print("─" * 60)
print("Sample Inference — first 5 from test set")
print("─" * 60)

for i, row in enumerate(test_rows[:5]):
    hyp = translate(row["src"])
    print(f"\n[{i+1}]")
    print(f"  Telugu   : {row['src']}")
    print(f"  Gondi    : {hyp}")
    print(f"  Reference: {row['ref']}")

# ─────────────────────────────────────────────
# 7. FULL TEST SET BATCH INFERENCE
# ─────────────────────────────────────────────
print(f"\n{'─' * 60}")
print(f"Full test set inference (batch_size={BATCH_SIZE}) …")
print("─" * 60)

all_sources    = [r["src"] for r in test_rows]
all_references = [r["ref"] for r in test_rows]
all_hypotheses = []

for i in tqdm(range(0, len(all_sources), BATCH_SIZE), desc="Translating"):
    batch_hyps = translate_batch(all_sources[i : i + BATCH_SIZE])
    all_hypotheses.extend(batch_hyps)

print(f"\n  Translated {len(all_hypotheses):,} sentences.")

# ─────────────────────────────────────────────
# 8. SAVE PREDICTIONS
# ─────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)
predictions_path = os.path.join(OUTPUT_DIR, "predictions.jsonl")
with open(predictions_path, "w", encoding="utf-8") as f:
    for src, ref, hyp in zip(all_sources, all_references, all_hypotheses):
        f.write(json.dumps(
            {"source": src, "reference": ref, "hypothesis": hyp},
            ensure_ascii=False
        ) + "\n")
print(f"  Predictions saved → {predictions_path}")

# ─────────────────────────────────────────────
# 9. COMPUTE chrF++ & BLEU
# ─────────────────────────────────────────────
try:
    import sacrebleu

    chrf = sacrebleu.corpus_chrf(all_hypotheses, [all_references], word_order=2)
    bleu = sacrebleu.corpus_bleu(all_hypotheses, [all_references])

    print(f"\n{'─' * 60}")
    print(f"  chrF++ : {chrf.score:.2f}")
    print(f"  BLEU   : {bleu.score:.2f}")
    print("─" * 60)

    scores_path = os.path.join(OUTPUT_DIR, "scores.json")
    with open(scores_path, "w") as f:
        json.dump(
            {"chrF++": round(chrf.score, 4), "BLEU": round(bleu.score, 4)},
            f, indent=2
        )
    print(f"  Scores saved → {scores_path}")

except ImportError:
    print("\n  sacrebleu not installed — run: pip install sacrebleu")
