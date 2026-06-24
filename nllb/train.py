#!/usr/bin/env python
# coding: utf-8

import os
os.environ["CUDA_VISIBLE_DEVICES"]   = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import csv
import torch
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
from datasets import Dataset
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
# 1. CONFIG
# ─────────────────────────────────────────────
_ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env")
load_dotenv(_ENV_PATH)

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HUB_REPO = "vishnu-vizz/nllb-telugu-gondi"   # set your HF username/repo-name

MODEL_ID    = "facebook/nllb-200-1.3B"
TRAIN_TSV   = "../data/combined_train_clean.tsv"
EVAL_TSV    = "../data/splits/validation.tsv"
_RUN_TS     = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR  = f"./adapters/nllb_telgon_{_RUN_TS}"
LOGGING_DIR = f"./adapters/nllb_logs_{_RUN_TS}"

SRC_COL = "Source_Text"
TGT_COL = "Translated_Text"

# NLLB language codes
SRC_LANG = "tel_Telu"   # Telugu — exists in NLLB-200
TGT_LANG = "wsg_Telu"   # Gondi (Adilabad) — new token we add
                         # wsg = ISO 639-3 code for Adilabad Gondi
                         # _Telu = Telugu script suffix (NLLB convention)

# Noise scale for Gondi embedding initialization
# Copies Telugu embedding + small Gaussian noise
# Small noise = starts close to Telugu phonetics, learns Gondi fast
EMBEDDING_NOISE_SCALE = 0.01

# Training hyper-params
MAX_SRC_LENGTH      = 256
MAX_TGT_LENGTH      = 256
LORA_RANK           = 32
LORA_ALPHA          = 64
LORA_DROPOUT        = 0.05
LEARNING_RATE       = 1e-5
WARMUP_RATIO        = 0.10
NUM_EPOCHS          = 10
BATCH_SIZE          = 8
GRAD_ACC_STEPS      = 2       # effective batch = 16
EVAL_STRATEGY       = "epoch"
SAVE_STRATEGY       = "epoch"
EARLY_STOP_PATIENCE = 5
LOAD_BEST_MODEL     = True
SEED                = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

# NLLB verified layer names (confirmed via named_modules inspection)
# q_proj, k_proj, v_proj, out_proj → 72x each (enc self + dec self + dec cross)
# fc1, fc2                         → 48x each (enc FFN + dec FFN)
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "out_proj",
    "fc1", "fc2",
]

# ─────────────────────────────────────────────
# 2. TOKENIZER + ADD GONDI LANGUAGE TOKEN
# ─────────────────────────────────────────────
print("Loading tokenizer …")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# Get Telugu token id BEFORE adding new token
# Used to initialize Gondi embedding from Telugu
tel_token_id = tokenizer.convert_tokens_to_ids(SRC_LANG)
print(f"  Telugu token : {SRC_LANG} → id {tel_token_id}")

# Add wsg_Telu as a new special token
num_added    = tokenizer.add_special_tokens({"additional_special_tokens": [TGT_LANG]})
wsg_token_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
print(f"  Gondi token  : {TGT_LANG} → id {wsg_token_id} (num_added={num_added})")

tokenizer.src_lang = SRC_LANG

# ─────────────────────────────────────────────
# 3. LOAD TSV — FORWARD ONLY (tel → gon)
# ─────────────────────────────────────────────
def load_tsv(path: str) -> Dataset:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            src = row[SRC_COL].strip()
            tgt = row[TGT_COL].strip()
            if src and tgt:
                rows.append({"src": src, "tgt": tgt})
    print(f"  Loaded {len(rows):,} pairs from {path}")
    return Dataset.from_list(rows)

print("\nLoading datasets …")
train_dataset = load_tsv(TRAIN_TSV)

if EVAL_TSV and os.path.exists(EVAL_TSV):
    eval_dataset = load_tsv(EVAL_TSV)
else:
    print("  No eval TSV — splitting 5% from train.")
    split = train_dataset.train_test_split(test_size=0.05, seed=SEED)
    train_dataset = split["train"]
    eval_dataset  = split["test"]

print(f"  Train: {len(train_dataset):,} | Eval: {len(eval_dataset):,}")

# ─────────────────────────────────────────────
# 4. TOKENIZE DATASET
# src → encoder (input_ids + attention_mask)
# tgt → decoder (labels) — prepend wsg_Telu BOS token
# ─────────────────────────────────────────────
def tokenize(batch):
    # Encoder: Telugu source
    tokenizer.src_lang = SRC_LANG
    model_inputs = tokenizer(
        batch["src"],
        max_length     = MAX_SRC_LENGTH,
        truncation     = True,
        padding        = "max_length",
        return_tensors = None,
    )

    # Decoder: Gondi target
    # Temporarily set src_lang to wsg_Telu so tokenizer
    # prepends the Gondi BOS token to target sequences
    tokenizer.src_lang = TGT_LANG
    labels = tokenizer(
        batch["tgt"],
        max_length     = MAX_TGT_LENGTH,
        truncation     = True,
        padding        = "max_length",
        return_tensors = None,
    )
    tokenizer.src_lang = SRC_LANG  # reset

    # Mask padding tokens with -100 so loss ignores them
    model_inputs["labels"] = np.array([
        [-100 if token == tokenizer.pad_token_id else token
         for token in label]
        for label in labels["input_ids"]
    ], dtype=np.int64)
    return model_inputs

print("\nTokenizing datasets …")
train_tokenized = train_dataset.map(
    tokenize,
    batched        = True,
    batch_size     = 1000,
    remove_columns = ["src", "tgt"],
    desc           = "Tokenizing train",
)
eval_tokenized = eval_dataset.map(
    tokenize,
    batched        = True,
    batch_size     = 1000,
    remove_columns = ["src", "tgt"],
    desc           = "Tokenizing eval",
)

train_tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
eval_tokenized.set_format(type="torch",  columns=["input_ids", "attention_mask", "labels"])
print(f"  Tokenized — Train: {len(train_tokenized):,} | Eval: {len(eval_tokenized):,}")

# ─────────────────────────────────────────────
# 5. MODEL
# ─────────────────────────────────────────────
print("\nLoading model …")
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_ID,
    device_map = {"": 0},
    dtype      = torch.bfloat16,  
)
model.config.use_cache = False

# ─────────────────────────────────────────────
# 6. RESIZE EMBEDDINGS + INITIALIZE GONDI TOKEN
#
# Verified via data_ptr() inspection:
#   model.shared, encoder.embed_tokens, decoder.embed_tokens, lm_head
#   ALL share the same memory address — they are the same tensor.
#   Updating model.shared once propagates to all four automatically.
# ─────────────────────────────────────────────
print(f"\nResizing embeddings for new token {TGT_LANG} …")
model.resize_token_embeddings(len(tokenizer))

with torch.no_grad():
    device = model.model.shared.weight.device   # get model device

    tel_embedding = model.model.shared.weight[tel_token_id].clone().float()

    # Create noise on the same device as the model
    noise = torch.normal(
        mean = 0.0,
        std  = EMBEDDING_NOISE_SCALE * tel_embedding.std(),
        size = tel_embedding.shape,
    ).to(device)                                # ← move noise to cuda:0

    gondi_embedding = (tel_embedding + noise).to(model.model.shared.weight.dtype)

    model.model.shared.weight[wsg_token_id] = gondi_embedding

    cos_sim = torch.nn.functional.cosine_similarity(
        tel_embedding.unsqueeze(0),
        gondi_embedding.float().unsqueeze(0)
    ).item()
    print(f"  Telugu embedding norm : {tel_embedding.norm():.4f}")
    print(f"  Gondi  embedding norm : {gondi_embedding.float().norm():.4f}")
    print(f"  Cosine similarity     : {cos_sim:.6f}  (expected ~0.999)")

# Force decoder to start generation with Gondi language token
model.config.forced_bos_token_id = wsg_token_id
print(f"  forced_bos_token_id   : {wsg_token_id} ({TGT_LANG})")

# ─────────────────────────────────────────────
# 7. LORA CONFIG
# modules_to_save is intentionally omitted — using it wraps shared in a
# ModulesToSaveWrapper whose weights don't survive merge_and_unload().
# The Gondi embedding is saved separately as gondi_embedding.pt instead.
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
# 8. CHECKPOINT EMBEDDING CALLBACK
# Saves gondi_embedding.pt inside every checkpoint directory so each
# saved checkpoint is self-contained (embedding + adapter together).
# ─────────────────────────────────────────────
class SaveGondiEmbeddingCallback(TrainerCallback):
    def __init__(self, peft_model, wsg_token_id):
        self._model       = peft_model
        self._wsg_token_id = wsg_token_id

    def on_save(self, args, state, control, **kwargs):
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt_dir):
            return
        with torch.no_grad():
            emb = (self._model.base_model.model.model.shared
                   .weight[self._wsg_token_id].cpu().float())
        torch.save(
            {"wsg_token_id": self._wsg_token_id, "embedding": emb},
            os.path.join(ckpt_dir, "gondi_embedding.pt"),
        )

# ─────────────────────────────────────────────
# 9. DATA COLLATOR
# ─────────────────────────────────────────────
collator = DataCollatorForSeq2Seq(
    tokenizer          = tokenizer,
    model              = model,
    padding            = True,
    pad_to_multiple_of = 8,
    return_tensors     = "pt",
)

# ─────────────────────────────────────────────
# 10. TRAINING ARGUMENTS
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
    load_best_model_at_end      = LOAD_BEST_MODEL,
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
# 11. TRAINER
# ─────────────────────────────────────────────
trainer = Seq2SeqTrainer(
    model         = model,
    args          = training_args,
    train_dataset = train_tokenized,
    eval_dataset  = eval_tokenized,
    processing_class     = tokenizer,
    data_collator = collator,
    callbacks     = [
        EarlyStoppingCallback(
            early_stopping_patience  = EARLY_STOP_PATIENCE,
            early_stopping_threshold = 0.001,
        ),
        SaveGondiEmbeddingCallback(model, wsg_token_id),
    ],
)

# ─────────────────────────────────────────────
# 12. TRAIN
# ─────────────────────────────────────────────
print("\n🚀 Starting training …")
trainer.train()

# ─────────────────────────────────────────────
# 13. SAVE ADAPTER + TOKENIZER + GONDI EMBEDDING
# ─────────────────────────────────────────────
print("\nSaving LoRA adapter weights …")
adapter_save_path = os.path.join(OUTPUT_DIR, "lora_adapter_final")
trainer.model.save_pretrained(adapter_save_path)
tokenizer.save_pretrained(adapter_save_path)
print(f"  Adapter saved to: {adapter_save_path}")

# Save the Gondi embedding separately so infer.py can apply it after
# merge_and_unload() without needing modules_to_save plumbing.
embedding_save_path = os.path.join(adapter_save_path, "gondi_embedding.pt")
with torch.no_grad():
    gondi_emb = trainer.model.base_model.model.model.shared.weight[wsg_token_id].cpu().float()
torch.save(
    {"wsg_token_id": wsg_token_id, "embedding": gondi_emb},
    embedding_save_path,
)
print(f"  Gondi embedding saved to: {embedding_save_path}")

# ─────────────────────────────────────────────
# 14. MERGE BEST ADAPTER → FULL MODEL → PUSH TO HUB
# Load a fresh base model, apply the best adapter from disk, merge,
# restore the Gondi embedding, then push as a private HF repo.
# ─────────────────────────────────────────────
print("\nMerging LoRA adapter into base model …")
base_for_merge = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_ID,
    device_map = {"": 0},
    torch_dtype = torch.bfloat16,
)
base_for_merge.resize_token_embeddings(len(tokenizer))
base_for_merge.config.forced_bos_token_id = wsg_token_id

peft_for_merge = PeftModel.from_pretrained(base_for_merge, adapter_save_path)
merged_model   = peft_for_merge.merge_and_unload()

# Restore Gondi embedding (not part of LoRA weights)
payload = torch.load(embedding_save_path, map_location="cpu")
with torch.no_grad():
    merged_model.model.shared.weight[payload["wsg_token_id"]] = (
        payload["embedding"]
        .to(merged_model.model.shared.weight.dtype)
        .to(merged_model.model.shared.weight.device)
    )
print("  Embedding restored in merged model.")

merged_save_path = os.path.join(OUTPUT_DIR, "merged_full_model")
merged_model.save_pretrained(merged_save_path)
tokenizer.save_pretrained(merged_save_path)
print(f"  Merged model saved to: {merged_save_path}")

print(f"\nPushing merged model to Hub as private repo: {HUB_REPO} …")
merged_model.push_to_hub(HUB_REPO, token=HF_TOKEN, private=True)
tokenizer.push_to_hub(HUB_REPO, token=HF_TOKEN, private=True)
print("  Done.")