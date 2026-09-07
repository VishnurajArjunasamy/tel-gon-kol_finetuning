#!/usr/bin/env python
# coding: utf-8

import os
os.environ["CUDA_VISIBLE_DEVICES"]   = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import csv
import re
import unicodedata
import torch
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
from datasets import Dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    EarlyStoppingCallback,
    DataCollatorForSeq2Seq,
    TrainerCallback,
)
from peft import LoraConfig, TaskType, get_peft_model, PeftModel

# ─────────────────────────────────────────────
# TEXT NORMALIZATION  (mirrors create_splits.py)
# ─────────────────────────────────────────────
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

def _normalize(text: str) -> str:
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

# ─────────────────────────────────────────────
# 1. EXPERIMENT CONFIG
#
# Set EXP to one of:
#   "exp1_bidir"          tel↔gon   gold only (25k pairs)
#   "exp2_synth_all"      tel↔gon   gold + all 72k synth
#   "exp3_synth_filtered" tel↔gon   gold + synth Sum_PPL ≤ 2000
#   "exp4_kolami"         tel↔gon + tel↔kol   gold + kolami
#   "exp5_backtrans"      tel↔gon   gold + 3k backtranslated
#   "exp6_synth_bt"       tel↔gon   gold + synth Sum_PPL ≤ 2000 + backtranslated
#   "exp7_all"            tel↔gon   gold + all synth + backtranslated
#   "exp8_combined"       tel↔gon + tel↔kol   gold + synth PPL≤2000 + backtrans + kolami
# ─────────────────────────────────────────────
EXP = "exp8_combined"

EXPERIMENTS = {
    #                           bidir  synth  synth_ppl  kolami  backtrans
    "exp1_bidir":          dict(bidir=True,  synth=False, synth_ppl=None, kolami=False, backtrans=False),
    "exp2_synth_all":      dict(bidir=True,  synth=True,  synth_ppl=None, kolami=False, backtrans=False),
    "exp3_synth_filtered": dict(bidir=True,  synth=True,  synth_ppl=2000, kolami=False, backtrans=False),
    "exp4_kolami":         dict(bidir=True,  synth=False, synth_ppl=None, kolami=True,  backtrans=False),
    "exp5_backtrans":      dict(bidir=True,  synth=False, synth_ppl=None, kolami=False, backtrans=True),
    "exp6_synth_bt":       dict(bidir=True,  synth=True,  synth_ppl=2000, kolami=False, backtrans=True),
    "exp7_all":            dict(bidir=True,  synth=True,  synth_ppl=None, kolami=False, backtrans=True),
    "exp8_combined":       dict(bidir=True,  synth=True,  synth_ppl=2000, kolami=True,  backtrans=True),
}
cfg = EXPERIMENTS[EXP]

# ─────────────────────────────────────────────
# 2. PATHS & KEYS
# ─────────────────────────────────────────────
_ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env")
load_dotenv(_ENV_PATH)

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HUB_REPO = "vishnu-vizz/nllb-telugu-gondi"

MODEL_ID    = "facebook/nllb-200-1.3B"
TRAIN_TSV   = "../data/splits/train.tsv"        # tel→gon base train
EVAL_TSV    = "../data/splits/validation.tsv"   # tel→gon only (primary direction)
SYNTH_TSV      = "../data/root_sub_synth_data.tsv"
KOLAMI_TSV     = "../data/kolami_splits/train.tsv"
BACKTRANS_TSV  = "../data/backtranslated/backtranslations.tsv"

_RUN_TS     = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR  = f"./adapters/nllb_telgon_{EXP}_{_RUN_TS}"
LOGGING_DIR = f"./adapters/nllb_logs_{EXP}_{_RUN_TS}"

# Set to a checkpoint path to resume an interrupted run, e.g.:
#   RESUME_FROM = "./adapters/nllb_telgon_exp2_synth_all_20260803_225624/checkpoint-48936"
# Set to None to start fresh.
RESUME_FROM = None

# ─────────────────────────────────────────────
# 3. LANGUAGE TOKENS
# ─────────────────────────────────────────────
SRC_LANG     = "tel_Telu"   # Telugu  — native NLLB token
GONDI_LANG   = "wsg_Telu"   # Gondi   — new custom token
KOLAMI_LANG  = "kol_Telu"   # Kolami  — new custom token (exp4 only)
                             # Update to proper ISO 639-3 code if needed

# ─────────────────────────────────────────────
# 4. HYPERPARAMETERS
# ─────────────────────────────────────────────
EMBEDDING_NOISE_SCALE = 0.01
MAX_SRC_LENGTH        = 256
MAX_TGT_LENGTH        = 256
LORA_RANK             = 32
LORA_ALPHA            = 64
LORA_DROPOUT          = 0.05
LEARNING_RATE         = 1e-5
WARMUP_RATIO          = 0.10
NUM_EPOCHS            = 10
BATCH_SIZE            = 4
GRAD_ACC_STEPS        = 4
EVAL_STRATEGY         = "epoch"
SAVE_STRATEGY         = "epoch"
EARLY_STOP_PATIENCE   = 5
SEED                  = 42

LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]

torch.manual_seed(SEED)
np.random.seed(SEED)

# ─────────────────────────────────────────────
# 5. TOKENIZER — add custom language tokens
# ─────────────────────────────────────────────
print("Loading tokenizer …")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

tel_token_id = tokenizer.convert_tokens_to_ids(SRC_LANG)
print(f"  Telugu : {SRC_LANG} → id {tel_token_id}")

new_tokens = [GONDI_LANG]
if cfg["kolami"]:
    new_tokens.append(KOLAMI_LANG)

n_added = tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})
gondi_token_id  = tokenizer.convert_tokens_to_ids(GONDI_LANG)
kolami_token_id = tokenizer.convert_tokens_to_ids(KOLAMI_LANG) if cfg["kolami"] else None
print(f"  Gondi  : {GONDI_LANG} → id {gondi_token_id}  (added={n_added})")
if cfg["kolami"]:
    print(f"  Kolami : {KOLAMI_LANG} → id {kolami_token_id}")

tokenizer.src_lang = SRC_LANG

# ─────────────────────────────────────────────
# 6. DATA LOADING
# ─────────────────────────────────────────────
def load_pairs(path, src_col="Source_Text", tgt_col="Translated_Text"):
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            src = row[src_col].strip()
            tgt = row[tgt_col].strip()
            if src and tgt:
                rows.append({"src": src, "tgt": tgt})
    return rows

def load_synth(path, ppl_max=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            tel = _normalize(row["Telugu"].strip())
            gon = _normalize(row["Gondi"].strip())
            if not (tel and gon and _HAS_WORD.search(tel) and _HAS_WORD.search(gon)):
                continue
            if ppl_max is not None and float(row["Sum_PPL"]) > ppl_max:
                continue
            rows.append({"src": tel, "tgt": gon})
    return rows

def load_backtrans(path):
    # backtranslations.tsv: source_file | Gondi (original) | Telugu (backtranslated)
    # Returns {"src": Telugu_backtrans, "tgt": Gondi_original} — tel→gon format.
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            tel = _normalize(row["Telugu"].strip())
            gon = _normalize(row["Gondi"].strip())
            if not (tel and gon and _HAS_WORD.search(tel) and _HAS_WORD.search(gon)):
                continue
            rows.append({"src": tel, "tgt": gon})
    return rows

# Base tel→gon pairs
base_pairs = load_pairs(TRAIN_TSV)
print(f"\nBase tel→gon pairs : {len(base_pairs):,}  ({TRAIN_TSV})")

# Synth pairs
synth_pairs = []
if cfg["synth"]:
    synth_pairs = load_synth(SYNTH_TSV, ppl_max=cfg["synth_ppl"])
    tag = f"Sum_PPL ≤ {cfg['synth_ppl']}" if cfg["synth_ppl"] else "all"
    print(f"Synth pairs ({tag}): {len(synth_pairs):,}")

# Kolami pairs
kolami_pairs = []
if cfg["kolami"]:
    kolami_pairs = load_pairs(KOLAMI_TSV)
    print(f"Kolami tel→kol pairs: {len(kolami_pairs):,}")

# Backtranslated pairs (Gondi monolingual → backtranslated Telugu)
backtrans_pairs = []
if cfg["backtrans"]:
    backtrans_pairs = load_backtrans(BACKTRANS_TSV)
    print(f"Backtrans pairs     : {len(backtrans_pairs):,}")

# ─────────────────────────────────────────────
# 7. BUILD DIRECTIONAL TRAINING SET
#    Each example carries its src/tgt language so
#    tokenization can be applied correctly per direction.
# ─────────────────────────────────────────────
def make_directional(pairs, src_lang, tgt_lang):
    return [{"src": p["src"], "tgt": p["tgt"],
             "src_lang": src_lang, "tgt_lang": tgt_lang}
            for p in pairs]

all_train = []

# tel→gon (primary): gold + synth (tel→gon format) + backtrans (tel→gon format)
_tel_gon_pairs = base_pairs + synth_pairs + backtrans_pairs
tel_gon = make_directional(_tel_gon_pairs, SRC_LANG, GONDI_LANG)
all_train.extend(tel_gon)
print(f"\ntel→gon (primary)  : {len(tel_gon):,}")

# gon→tel (reverse): flip all the same pairs
if cfg["bidir"]:
    gon_tel = make_directional(
        [{"src": p["tgt"], "tgt": p["src"]} for p in _tel_gon_pairs],
        GONDI_LANG, SRC_LANG,
    )
    all_train.extend(gon_tel)
    print(f"gon→tel (reverse)  : {len(gon_tel):,}")

# tel→kol and kol→tel
if cfg["kolami"]:
    tel_kol = make_directional(kolami_pairs, SRC_LANG, KOLAMI_LANG)
    all_train.extend(tel_kol)
    print(f"tel→kol            : {len(tel_kol):,}")
    if cfg["bidir"]:
        kol_tel = make_directional(
            [{"src": p["tgt"], "tgt": p["src"]} for p in kolami_pairs],
            KOLAMI_LANG, SRC_LANG,
        )
        all_train.extend(kol_tel)
        print(f"kol→tel (reverse)  : {len(kol_tel):,}")

import random
random.Random(SEED).shuffle(all_train)
print(f"\nTotal train examples (after shuffle): {len(all_train):,}")

# ─────────────────────────────────────────────
# 8. TOKENIZATION
#    Group by (src_lang, tgt_lang), tokenize each group
#    with the correct language pair, then concatenate.
# ─────────────────────────────────────────────
from collections import defaultdict

def make_tokenize_fn(src_lang, tgt_lang):
    def tokenize(batch):
        tokenizer.src_lang = src_lang
        model_inputs = tokenizer(
            batch["src"],
            max_length     = MAX_SRC_LENGTH,
            truncation     = True,
            padding        = "max_length",
            return_tensors = None,
        )
        tokenizer.src_lang = tgt_lang
        labels = tokenizer(
            batch["tgt"],
            max_length     = MAX_TGT_LENGTH,
            truncation     = True,
            padding        = "max_length",
            return_tensors = None,
        )
        tokenizer.src_lang = SRC_LANG  # reset
        model_inputs["labels"] = np.array([
            [-100 if t == tokenizer.pad_token_id else t for t in label]
            for label in labels["input_ids"]
        ], dtype=np.int64)
        return model_inputs
    return tokenize

def tokenize_group(rows, src_lang, tgt_lang, desc):
    ds = Dataset.from_list([{"src": r["src"], "tgt": r["tgt"]} for r in rows])
    return ds.map(
        make_tokenize_fn(src_lang, tgt_lang),
        batched        = True,
        batch_size     = 1000,
        remove_columns = ["src", "tgt"],
        desc           = desc,
    )

# Group by direction
groups = defaultdict(list)
for row in all_train:
    groups[(row["src_lang"], row["tgt_lang"])].append(row)

print("\nTokenizing datasets …")
tokenized_parts = []
for (src_lang, tgt_lang), rows in groups.items():
    tok = tokenize_group(rows, src_lang, tgt_lang, f"Tok {src_lang}→{tgt_lang}")
    tok.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    tokenized_parts.append(tok)

train_tokenized = concatenate_datasets(tokenized_parts)
train_tokenized = train_tokenized.shuffle(seed=SEED)

# Eval: always tel→gon only
print(f"\nLoading eval set …  ({EVAL_TSV})")
eval_rows = load_pairs(EVAL_TSV)
eval_ds   = Dataset.from_list([{"src": r["src"], "tgt": r["tgt"]} for r in eval_rows])
eval_tokenized = eval_ds.map(
    make_tokenize_fn(SRC_LANG, GONDI_LANG),
    batched        = True,
    batch_size     = 1000,
    remove_columns = ["src", "tgt"],
    desc           = "Tok eval",
)
eval_tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

print(f"  Train: {len(train_tokenized):,} | Eval: {len(eval_tokenized):,}")

# ─────────────────────────────────────────────
# 9. MODEL
# ─────────────────────────────────────────────
print("\nLoading model …")
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_ID,
    device_map = {"": 0},
    dtype      = torch.bfloat16,
)
model.config.use_cache = False

# ─────────────────────────────────────────────
# 10. RESIZE EMBEDDINGS + INITIALIZE CUSTOM TOKENS
#     Copy Telugu embedding + small Gaussian noise
#     for each new language token.
# ─────────────────────────────────────────────
print(f"\nResizing embeddings …")
model.resize_token_embeddings(len(tokenizer))

with torch.no_grad():
    device     = model.model.shared.weight.device
    tel_emb    = model.model.shared.weight[tel_token_id].clone().float()

    def init_token(token_id, name):
        noise = torch.normal(0.0, EMBEDDING_NOISE_SCALE * tel_emb.std(),
                             size=tel_emb.shape).to(device)
        emb   = (tel_emb + noise).to(model.model.shared.weight.dtype)
        model.model.shared.weight[token_id] = emb
        cos = torch.nn.functional.cosine_similarity(
            tel_emb.unsqueeze(0), emb.float().unsqueeze(0)).item()
        print(f"  {name} (id={token_id}): cosine sim to Telugu = {cos:.6f}")

    init_token(gondi_token_id, GONDI_LANG)
    if cfg["kolami"]:
        init_token(kolami_token_id, KOLAMI_LANG)

# Primary generation direction → Gondi (infer.py can override per direction)
model.config.forced_bos_token_id = gondi_token_id

# ─────────────────────────────────────────────
# 11. LORA
# ─────────────────────────────────────────────
print("\nApplying LoRA …")
lora_config = LoraConfig(
    r                 = LORA_RANK,
    lora_alpha        = LORA_ALPHA,
    lora_dropout      = LORA_DROPOUT,
    target_modules    = LORA_TARGET_MODULES,
    task_type         = TaskType.SEQ_2_SEQ_LM,
    bias              = "none",
    init_lora_weights = "gaussian",
    inference_mode    = False,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
model.enable_input_require_grads()

# ─────────────────────────────────────────────
# 12. CHECKPOINT CALLBACK — save all custom embeddings
# ─────────────────────────────────────────────
class SaveCustomEmbeddingsCallback(TrainerCallback):
    """Saves every custom language-token embedding at each checkpoint."""
    def __init__(self, peft_model, token_ids: dict):
        self._model    = peft_model
        self._token_ids = token_ids   # {filename: token_id}

    def on_save(self, args, state, control, **kwargs):
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt_dir):
            return
        shared = self._model.base_model.model.model.shared.weight
        for fname, tid in self._token_ids.items():
            emb = shared[tid].detach().cpu().float()
            torch.save({"token_id": tid, "embedding": emb},
                       os.path.join(ckpt_dir, fname))

custom_token_ids = {"gondi_embedding.pt": gondi_token_id}
if cfg["kolami"]:
    custom_token_ids["kolami_embedding.pt"] = kolami_token_id

# ─────────────────────────────────────────────
# 13. DATA COLLATOR
# ─────────────────────────────────────────────
collator = DataCollatorForSeq2Seq(
    tokenizer          = tokenizer,
    model              = model,
    padding            = True,
    pad_to_multiple_of = 8,
    return_tensors     = "pt",
)

# ─────────────────────────────────────────────
# 14. TRAINING ARGUMENTS
# ─────────────────────────────────────────────
training_args = Seq2SeqTrainingArguments(
    output_dir                  = OUTPUT_DIR,
    num_train_epochs            = NUM_EPOCHS,
    per_device_train_batch_size = BATCH_SIZE,
    per_device_eval_batch_size  = BATCH_SIZE,
    gradient_accumulation_steps = GRAD_ACC_STEPS,
    learning_rate               = LEARNING_RATE,
    lr_scheduler_type           = "cosine",
    warmup_ratio                = WARMUP_RATIO,
    bf16                        = True,
    fp16                        = False,
    optim                       = "paged_adamw_8bit",
    gradient_checkpointing      = False,
    eval_strategy               = EVAL_STRATEGY,
    save_strategy               = SAVE_STRATEGY,
    save_total_limit            = NUM_EPOCHS,
    load_best_model_at_end      = True,
    metric_for_best_model       = "eval_loss",
    greater_is_better           = False,
    predict_with_generate       = False,
    generation_max_length       = MAX_TGT_LENGTH,
    logging_dir                 = LOGGING_DIR,
    logging_steps               = 10,
    report_to                   = ["tensorboard"],
    seed                        = SEED,
    dataloader_num_workers      = 0,
    remove_unused_columns       = False,
)

# ─────────────────────────────────────────────
# 15. TRAINER
# ─────────────────────────────────────────────
trainer = Seq2SeqTrainer(
    model            = model,
    args             = training_args,
    train_dataset    = train_tokenized,
    eval_dataset     = eval_tokenized,
    processing_class = tokenizer,
    data_collator    = collator,
    callbacks        = [
        EarlyStoppingCallback(
            early_stopping_patience  = EARLY_STOP_PATIENCE,
            early_stopping_threshold = 0.001,
        ),
        SaveCustomEmbeddingsCallback(model, custom_token_ids),
    ],
)

# ─────────────────────────────────────────────
# 16. TRAIN
# ─────────────────────────────────────────────
print(f"\nStarting training — EXP: {EXP}")
print(f"  bidir={cfg['bidir']}  synth={cfg['synth']}  "
      f"synth_ppl={cfg['synth_ppl']}  kolami={cfg['kolami']}")
trainer.train(resume_from_checkpoint=RESUME_FROM)

# ─────────────────────────────────────────────
# 17. SAVE ADAPTER + EMBEDDINGS
# ─────────────────────────────────────────────
print("\nSaving LoRA adapter …")
adapter_path = os.path.join(OUTPUT_DIR, "lora_adapter_final")
trainer.model.save_pretrained(adapter_path)
tokenizer.save_pretrained(adapter_path)

shared = trainer.model.base_model.model.model.shared.weight
for fname, tid in custom_token_ids.items():
    emb = shared[tid].detach().cpu().float()
    torch.save({"token_id": tid, "embedding": emb},
               os.path.join(adapter_path, fname))
    print(f"  Saved {fname}")

# ─────────────────────────────────────────────
# 18. MERGE → FULL MODEL → PUSH TO HUB
# ─────────────────────────────────────────────
print("\nMerging LoRA adapter into base model …")
base = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_ID, device_map={"": 0}, torch_dtype=torch.bfloat16
)
base.resize_token_embeddings(len(tokenizer))
base.config.forced_bos_token_id = gondi_token_id

merged = PeftModel.from_pretrained(base, adapter_path).merge_and_unload()

# Restore all custom embeddings
for fname, tid in custom_token_ids.items():
    payload = torch.load(os.path.join(adapter_path, fname), map_location="cpu")
    with torch.no_grad():
        merged.model.shared.weight[payload["token_id"]] = (
            payload["embedding"]
            .to(merged.model.shared.weight.dtype)
            .to(merged.model.shared.weight.device)
        )
    print(f"  Restored {fname}")

merged_path = os.path.join(OUTPUT_DIR, "merged_full_model")
merged.save_pretrained(merged_path)
tokenizer.save_pretrained(merged_path)
print(f"  Merged model saved → {merged_path}")

if HF_TOKEN:
    print(f"\nPushing to Hub: {HUB_REPO} …")
    merged.push_to_hub(HUB_REPO, token=HF_TOKEN, private=True)
    tokenizer.push_to_hub(HUB_REPO, token=HF_TOKEN, private=True)
    print("  Done.")
else:
    print("\nNo HF_TOKEN — skipping Hub push.")
