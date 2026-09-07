# Telugu → Gondi NMT Pipeline

Fine-tuning `facebook/nllb-200-1.3B` with LoRA for Telugu → Gondi (Adilabad, `wsg_Telu`) translation.

---

## Repository layout

```
├── Telugu-Gondi/               ← clone of https://github.com/plural-param/Telugu-Gondi.git
│   └── Gondi_translation/
│       └── Postedited/
│           ├── Tel_Gon_part1/
│           ├── Tel_Gon_part2/
│           └── Tel_Gon_part3/
├── data/
│   ├── tel_wsg_scraped_jun24.tsv   ← scraped Telugu-Gondi pairs
│   └── splits/                     ← created by create_splits.py
│       ├── test.tsv
│       ├── validation.tsv
│       └── train.tsv               ← postedited + scraped, normalised, deduped, chunked
├── data_preprocessing/
│   ├── create_splits.py       ← splits + normalization in one step
│   └── prepare_rating_set.py  ← prep human-eval rating set for inference
└── nllb/
    ├── train.py
    ├── infer.py
    └── adapters/               ← all training runs land here
```

---

## Dataset

### Sources

| Source | Raw pairs | Split destination |
|---|---:|---|
| Tel_Gon_part1 (postedited) | 4,971 | 500 test · 500 val · 3,971 train |
| Tel_Gon_part2 (postedited) | 4,637 | train |
| Tel_Gon_part3 (postedited) | 4,995 | train |
| tel_wsg_scraped_jun24.tsv  | 5,604 | train |
| **Total raw** | **20,207** | |

### Processing (train only)

| Stage | Pairs | Dropped |
|---|---:|---:|
| Raw loaded | 19,207 | — |
| After normalisation (NFC, quotes, whitespace) | 19,207 | 0 |
| After short-sentence chunking (< 3 words) | 18,410 | 797 |
| After length-ratio filter (> 4.0) | 18,400 | 10 |
| After dedup + cross-split source scrub | 17,799 | 601 |

### Final splits

| Split | Sentences | Source |
|---|---:|---|
| train | 17,799 | all sources, fully processed |
| validation | 500 | random sample from Tel_Gon_part1, seed=42 |
| test | 500 | random sample from Tel_Gon_part1, seed=42 |

Test and validation sets are fixed — re-running `create_splits.py` always produces the same 1,000 sentences.

---

## Results

Model: `nllb_telgon_20260624_144057` — NLLB-200-1.3B + LoRA (r=32, α=64), 10 epochs on 17,799 training pairs.

### Automatic metrics (test set, 500 sentences)

| Metric | Score |
|---|---:|
| chrF++ | 37.88 |
| BLEU | 19.82 |

### Training loss

| Epoch | Train loss | Eval loss |
|---:|---:|---:|
| 1  | 4.6447 | 3.6201 |
| 2  | 3.4768 | 3.0019 |
| 3  | 3.0703 | 2.7399 |
| 4  | 2.8419 | 2.5876 |
| 5  | 2.7048 | 2.4914 |
| 6  | 2.6115 | 2.4326 |
| 7  | 2.5494 | 2.3931 |
| 8  | 2.5207 | 2.3740 |
| 9  | 2.5059 | 2.3675 |
| 10 | 2.4902 | 2.3660 |

Best checkpoint: epoch 10 (eval loss 2.3660).

---

## Step 1 — Clone the Telugu-Gondi data

```bash
# from the TELGON root
git clone https://github.com/plural-param/Telugu-Gondi.git Telugu-Gondi
```

The `Postedited/` folder contains per-annotator batches named `*teIDX_<N>.txt`.
Each file is a TSV with columns `Source_Text` (Telugu) and `Translated_Text` (Gondi).

---

## Step 2 — Create train / validation / test splits

```bash
python data_preprocessing/create_splits.py
```

**Split logic (fixed, never changes):**

| Split      | Source                           | Files            |
|------------|----------------------------------|------------------|
| test       | `Tel_Gon_part1` only             | `teIDX_0` – `4`  |
| validation | `Tel_Gon_part1` only             | `teIDX_5` – `9`  |
| train      | All folders, all remaining files | `teIDX_10+`      |

Output → `data/splits/{train,validation,test}.tsv`

The script also runs the full normalization pipeline on all splits (NFC, quote normalization,
whitespace collapse, punctuation spacing, length-ratio filter, deduplication) so the output
files are ready for training with no extra steps.

> When new annotator folders are added under `Postedited/`, just re-run this script.
> The test and validation sets remain locked to the fixed 500-sentence samples from `Tel_Gon_part1`.

---

## Step 3 — Train

```bash
cd nllb
python train.py
```

The script:
- Adds `wsg_Telu` as a new language token, initialized from the Telugu embedding
- Fine-tunes with LoRA (r=32, α=64) on all attention + FFN layers
- Saves a `gondi_embedding.pt` alongside every checkpoint
- After training, merges the best adapter into the base model and saves a full model
- Pushes the merged model to HuggingFace Hub as a private repo

**Each run creates a timestamped folder** under `adapters/`, e.g.:

```
adapters/nllb_telgon_20240624_143022/
├── checkpoint-383/
│   └── gondi_embedding.pt
├── ...
├── lora_adapter_final/
│   └── gondi_embedding.pt
└── merged_full_model/       ← use this path in infer.py
```

**Key config** (top of `train.py`):

| Variable     | Default                                   | Description                              |
|--------------|-------------------------------------------|------------------------------------------|
| `TRAIN_TSV`  | `../data/splits/train.tsv`                | Training data  |
| `EVAL_TSV`   | `../data/splits/validation.tsv`           | Validation data                          |
| `HUB_REPO`   | `"<HF_ID>/nllb-telugu-gondi"`             | HuggingFace repo to push to             |
| `NUM_EPOCHS` | `10`                                      |                                          |
| `BATCH_SIZE` | `8`                                       | Per-device; effective batch = 16         |


---

## Step 4 — Inference

Open `nllb/infer.py` and set `MERGED_MODEL_PATH` to the `merged_full_model` folder
from the run you want to evaluate:

```python
MERGED_MODEL_PATH = "./adapters/nllb_telgon_20240624_143022/merged_full_model"
```

Then run:

```bash
cd nllb
python infer.py
```

The script:
- Loads the merged model directly (no PeftModel, Gondi embedding already merged in)
- Runs beam search (10 beams) on `data/splits/test.tsv`
- Saves all predictions to `<run_dir>/inference/predictions.jsonl`
- Computes and saves chrF++ and BLEU scores to `<run_dir>/inference/scores.json`

Install `sacrebleu` if not already present:

```bash
pip install sacrebleu
```

---

## Environment

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install transformers peft datasets sacrebleu tqdm python-dotenv bitsandbytes
```

HuggingFace token goes in `.env` at the repo root:

```
HF_TOKEN=hf_your_token_here
```
