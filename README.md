# ner-roberta

This branch replaces `xlm-roberta-base` at 32 tokens with
`allenai/longformer-large-4096` at 4,096 tokens, exported as ONNX with external
data and pushed as one `.tar`: a large, long-sequence model on the same task.

`longformer-large-4096` token-classification **NER** on the **MEDDOCAN** clinical
dataset, restricted to 3 entity classes (`PER`, `GPE`, `STREET`) with a BIO
tagging scheme — built to be packaged as a **Tensorleap** integration.

Tensorleap is inference-only: it loads a *pre-trained* model and analyzes its
predictions over the data. This repo therefore produces (a) the processed
dataset, and (b) a trained ONNX model, which the integration then consumes.

## Status

| Piece | State |
|---|---|
| Poetry env (Python 3.10) + ML stack + `code-loader` | ✅ done |
| Data pipeline → processed windows in `data/` | ✅ done |
| Fine-tuned model → float32-input ONNX (val entity-F1 **0.98** on 60 samples) | ✅ done |
| `leap_integration.py` + `leap.yaml` (Tensorleap integration) | ✅ done (`check_dataset` valid) |

## Layout

```
ner_roberta/
  config.py        # labels, entity mapping, window params, paths (import-light)
  tokenization.py  # custom punctuation-splitting word tokenizer (offset-preserving)
  data.py          # MEDDOCAN -> BIO -> subword -> sliding windows
  model.py         # model + float32-input ONNX export wrapper
  train.py         # fine-tune longformer-large (per-epoch checkpoints, live logs)
scripts/
  prepare_data.py  # build processed dataset into data/
  export_onnx.py   # export a trained checkpoint to ONNX (+ verify)
checkpoints/        # HF checkpoint written by training (gitignored)
model/              # longformer_large_4096.tar (Git LFS; uploaded to Tensorleap separately)
leap_integration.py # Tensorleap integration (decorator style)
leap.yaml           # Tensorleap config (entryFile, pythonVersion, include)
requirements.txt    # runtime deps for the platform (numpy, onnxruntime)
```

## Setup

Requires Python 3.10 (the active default 3.9 is too old for the stack). The
Poetry env is created in-project (`.venv/`).

```bash
poetry env use /path/to/python3.10
poetry install
```

Key pins: `datasets <3` (bigbio/meddocan uses a remote loading script via
`trust_remote_code`), `onnxruntime <1.20` (newer wheels drop Python 3.10),
`numpy <2`. Trained/verified with torch 2.12, transformers 4.57, code-loader
1.0.184; Apple-Silicon MPS used for training.

## Usage

```bash
# 1. Build the processed dataset into the data volume
poetry run python scripts/prepare_data.py

# 2. Fine-tune (Apple MPS / CUDA / CPU auto-detected)
poetry run python -m ner_roberta.train --epochs 1 --limit 240

# 3. Export the trained checkpoint to a float32-input ONNX (+ verify)
poetry run python scripts/export_onnx.py

# Or unpack the committed model for local runs of leap_integration.py
tar -xf model/longformer_large_4096.tar -C model
```

## Pipeline

1. **Custom tokenizer** — whitespace is normalized; every punctuation character
   is split into its own token, e.g. `"(hello.there!"` -> `("," "hello", ".",
   "there", "!")`. Punctuation is **kept** as tokens (not dropped), since it
   carries NER signal. Character offsets are preserved so MEDDOCAN entity spans
   align onto words.
2. **BIO labelling** — entity char spans are projected onto words; the first word
   of an entity gets `B-`, the rest `I-`. Subword tokenization then aligns
   labels to subwords (continuation subwords get the `I-` label).
3. **Windows** — one sample per document, length **4,096** (including `<s>`/`</s>`).
   Documents average about 1,000 tokens, so each sample is filled with the
   documents that follow it; only the last few of a split are padded. Every 10th
   sample (50 training, 25 validation) is rewritten in capitals without
   punctuation, with the same labels. The model was trained before these were
   added and fails on them, so the evaluation has a failure mode to find.
4. **Model** — `longformer-large-4096` + a 7-way token-classification head.
5. **Postprocess** — subwords merged back into words (belongs in
   visualizers/metrics, never baked into the model).

### Label scheme (7 labels)

`O`, `B-PER`/`I-PER`, `B-GPE`/`I-GPE`, `B-STREET`/`I-STREET`. Order is fixed in
`config.py` and matches the model's output axis.

### MEDDOCAN entity-type mapping (in `config.py`, adjustable)

| Our class | MEDDOCAN types |
|---|---|
| `PER` | `NOMBRE_SUJETO_ASISTENCIA`, `NOMBRE_PERSONAL_SANITARIO` |
| `GPE` | `TERRITORIO`, `PAIS` |
| `STREET` | `CALLE` |

All other MEDDOCAN PHI types are dropped.

## Dataset

`bigbio/meddocan` (`meddocan_bigbio_kb`): 500 train / 250 validation / 250 test
documents, giving **500** training and **250** validation samples. Splits used: `train` -> training, `validation` ->
validation.

## Model I/O contract

The ONNX takes **float32** inputs (so Tensorleap's float32 encoders feed it
directly; the wrapper casts to int64 internally) and returns raw logits (no
softmax):

| Tensor | Shape | Dtype |
|---|---|---|
| `input_ids` (in) | `[1, 4096]` | float32 |
| `attention_mask` (in) | `[1, 4096]` | float32 |
| `logits` (out) | `[1, 4096, 7]` | float32 |

The batch size is fixed at 1, so evaluate with batch size 1.

## Training results

1 epoch over 240 training samples, AdamW (lr 1e-5), batch 1, on MPS. A light
fine-tune: the point of this branch is the model's size and sequence length. Loss
is computed only on the first subword of each word (continuation/special/pad
positions masked to `-100`).

| Metric (60 validation samples) | Value |
|---|---|
| entity-F1 (micro) | **0.98** |
| token accuracy | 0.999 |

## Tensorleap integration

`leap_integration.py` (decorator style) exposes:

| Interface | Name(s) | Notes |
|---|---|---|
| `@tensorleap_preprocess` | — | reads `training.pkl.xz` / `validation.pkl.xz` from `data/longformer-4096` |
| `@tensorleap_input_encoder` | `input_ids`, `attention_mask` | unbatched `[4096]` float32 |
| `@tensorleap_gt_encoder` | `ner_labels`, `token_mask` | one-hot `[4096, 7]`; `token_mask` is the attention mask again, for the loss and metric (the platform does not accept a model-input encoder as a loss argument) |
| `@tensorleap_load_model` | — | ONNX `InferenceSession`; 1 prediction type `ner_logits` (7 labels) |
| `@tensorleap_custom_loss` | `token_ce_loss` | masked per-sample softmax cross-entropy |
| `@tensorleap_custom_metric` | `token_accuracy` | per-sample token accuracy (Upward) |
| `@tensorleap_metadata` | `meta` | doc id, window index, token/word counts, per-class entity counts, has_entity |
| `@tensorleap_custom_visualizer` | `ner_predicted`, `ner_ground_truth` | `TextMask` NER highlighting; tokens read from the `SamplePreprocessResponse` (no tokenizer needed at runtime) |
| `@tensorleap_integration_test` | — | kept thin: decorated calls + the ONNX inference only |

Validate locally with the skill's structured check:

```bash
poetry run python <skill>/scripts/tl_check.py "$(pwd)"   # expect isValid: true
```

## Data / model placement (Tensorleap conventions)

- **Dataset** -> `data/longformer-4096` (4 MB), bundled through `leap.yaml`, so no
  worker downloads anything at start. `NER_DATASET_DIR` points it at another folder.
  Built from [bigbio/meddocan](https://huggingface.co/datasets/bigbio/meddocan)
  (CC-BY-4.0) by `scripts/prepare_data.py`.
- **Model** -> `NER_MODEL_PATH` (default `model/longformer_large_4096.onnx`) for local runs; the
  `.tar` next to it is what `leap push -m` uploads.
- **Code / assets** the integration reads -> `leap.yaml` `include` (once the
  integration is authored).
