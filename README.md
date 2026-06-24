# Telugu → Gondi NMT Pipeline

Fine-tuning `facebook/nllb-200-1.3B` with LoRA for Telugu → Gondi (Adilabad, `wsg_Telu`) translation.

---

## Repository layout

```
TELGON/
├── Telugu-Gondi/               ← clone of https://github.com/plural-param/Telugu-Gondi.git
│   └── Gondi_translation/
│       └── Postedited/
│           ├── Tel_Gon_part1/ 
│           └── Tel_Gon_part2/
├── data/
│   ├── tel_wsg_scraped_jun24.tsv   ← scraped Telugu-Gondi pairs (Telugu_Sentence, Gondi_Sentence)
│   ├── splits/                     ← created by create_splits.py
│   │   ├── test.tsv
│   │   ├── validation.tsv
│   │   └── train.tsv
│   ├── combined_train_raw.tsv      ← created by combine.py
│   └── combined_train_clean.tsv   ← created by preprocess.py
├── data_preprocessing/
│   ├── create_splits.py
│   ├── combine.py
│   └── preprocess.py
└── nllb/
    ├── train.py
    ├── infer.py
    └── adapters/               ← all training runs land here
```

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

> When new annotator folders are added under `Postedited/`, just re-run this script.
> The test and validation sets remain locked to the first 10 files of `Tel_Gon_part1`.

---

## Step 3 — Combine train data from additional sources

`combine.py` merges the postedited train split with any extra TSV sources.

**To add a new source**, open `data_preprocessing/combine.py` and append an entry to `SOURCES`:

```python
SOURCES = [
    {
        "path":    os.path.join(ROOT, "data/splits/train.tsv"),
        "src_col": "Source_Text",       # ← column name in that file
        "tgt_col": "Translated_Text",
        "label":   "postedited",
    },
    {
        "path":    os.path.join(ROOT, "data/tel_wsg_scraped_jun24.tsv"),
        "src_col": "Telugu_Sentence",   # ← update to match the file's actual headers
        "tgt_col": "Gondi_Sentence",
        "label":   "scraped",
    },
    # add more sources here — just set src_col / tgt_col to match the file's headers
]
```

Then run:

```bash
python data_preprocessing/combine.py
```

Output → `data/combined_train_raw.tsv`

---

## Step 4 — Preprocess and normalize

```bash
python data_preprocessing/preprocess.py
```

Applies in order:
1. Unicode NFC normalization
2. Smart/curly quote normalization (16 variants → ASCII `"` or `'`), consecutive quote collapsing
3. Whitespace collapse (NBSP, zero-width, BOM included)
4. Punctuation spacing — no space before `, . ? ! ; :`, space after `, ; :`
5. Drop pairs where either side has fewer than 3 words
6. Drop exact-duplicate pairs
7. Drop pairs with character-length ratio > 4.0

Output → `data/combined_train_clean.tsv`

You can also run it on any file:

```bash
python data_preprocessing/preprocess.py input.tsv output.tsv
```

---

## Step 5 — Train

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
| `TRAIN_TSV`  | `../data/combined_train_clean.tsv`        | Training data  |
| `EVAL_TSV`   | `../data/splits/validation.tsv`           | Validation data                          |
| `HUB_REPO`   | `"<HF_ID>/nllb-telugu-gondi"`             | HuggingFace repo to push to             |
| `NUM_EPOCHS` | `10`                                      |                                          |
| `BATCH_SIZE` | `8`                                       | Per-device; effective batch = 16         |


---

## Step 6 — Inference and evaluation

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
