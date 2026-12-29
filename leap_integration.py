"""Tensorleap integration for Longformer-large MEDDOCAN NER (3-class BIO).

Decorator-style integration. The model is a float32-input ONNX token classifier
(input_ids/attention_mask [1,4096] -> logits [1,4096,7]); the dataset is read from
``data/`` via a config-driven path.
"""

import lzma
import os
import pickle
from typing import List

import numpy as np

from code_loader.contract.datasetclasses import (
    PredictionTypeHandler,
    PreprocessResponse,
    SamplePreprocessResponse,
)
from code_loader.contract.enums import (
    DataStateType,
    DatasetMetadataType,
    LeapDataType,
    MetricDirection,
)
from code_loader.contract.visualizer_classes import LeapText, LeapTextMask
from code_loader.inner_leap_binder.leapbinder_decorators import (
    tensorleap_custom_loss,
    tensorleap_custom_metric,
    tensorleap_custom_visualizer,
    tensorleap_gt_encoder,
    tensorleap_input_encoder,
    tensorleap_integration_test,
    tensorleap_load_model,
    tensorleap_metadata,
    tensorleap_preprocess,
)

from ner_roberta.config import (
    DATASET_DIR,
    ID2LABEL,
    LABEL2ID,
    LABELS,
    MODEL_PATH,
    NUM_LABELS,
    O_ID,
    REQUIRED_SAMPLES,
    SPECIAL_TOKENS,
    SUBWORD_PREFIX,
    WINDOW_SIZE,
)


# --------------------------------------------------------------------------- #
# Dataset access (bundled with the code, read via a config-driven path)
# --------------------------------------------------------------------------- #
_SPLIT_CACHE = {}


def _ensure_prepared(path: str) -> None:
    """If a processed split is missing, fetch + build it into DATASET_DIR.

    Lazy local convenience: the heavy prep deps (transformers/datasets) are
    imported only here, so the integration module stays import-light and the
    platform — where the dataset is bundled with the code — never runs
    this path. If the data is missing AND the prep deps are unavailable (e.g. on
    the platform), it raises a clear, actionable error instead of failing deep.
    """
    if os.path.exists(path):
        return
    try:
        from ner_roberta.data import prepare_dataset
    except ImportError as e:
        raise RuntimeError(
            f"Processed data is missing under {DATASET_DIR} and the prep "
            f"dependencies (transformers/datasets) are unavailable to build it "
            f"({e}). Place the prepared dataset in the data volume, or run "
            f"`python scripts/prepare_data.py` locally."
        ) from e
    prepare_dataset(DATASET_DIR)


def _load_split(state_key: str) -> dict:
    """Load a processed split pickle ({"sample_ids": [...], "samples": {...}})."""
    if state_key not in _SPLIT_CACHE:
        path = os.path.join(DATASET_DIR, f"{state_key}.pkl.xz")
        _ensure_prepared(path)
        with lzma.open(path, "rb") as f:
            _SPLIT_CACHE[state_key] = pickle.load(f)
    return _SPLIT_CACHE[state_key]


def _capped(sample_ids: List[str]) -> List[str]:
    """Limit a split to min(REQUIRED_SAMPLES, real length) sample_ids."""
    return sample_ids[:min(REQUIRED_SAMPLES, len(sample_ids))]


@tensorleap_preprocess()
def preprocess() -> List[PreprocessResponse]:
    train = _load_split("training")
    val = _load_split("validation")
    return [
        PreprocessResponse(
            sample_ids=_capped(train["sample_ids"]), data=train["samples"],
            state=DataStateType.training,
        ),
        PreprocessResponse(
            sample_ids=_capped(val["sample_ids"]), data=val["samples"],
            state=DataStateType.validation,
        ),
    ]


# --------------------------------------------------------------------------- #
# Input encoders (one per model input; unbatched [4096] float32)
# --------------------------------------------------------------------------- #
@tensorleap_input_encoder(name="input_ids", channel_dim=-1)
def input_ids_encoder(sample_id: str, preprocess: PreprocessResponse) -> np.ndarray:
    return preprocess.data[sample_id]["input_ids"].astype(np.float32)


@tensorleap_input_encoder(name="attention_mask", channel_dim=-1)
def attention_mask_encoder(sample_id: str, preprocess: PreprocessResponse) -> np.ndarray:
    return preprocess.data[sample_id]["attention_mask"].astype(np.float32)


# --------------------------------------------------------------------------- #
# Model (single output: per-token logits over the 7 BIO labels)
# --------------------------------------------------------------------------- #
prediction_types = [
    PredictionTypeHandler(name="ner_logits", labels=LABELS, channel_dim=-1),
]


@tensorleap_load_model(prediction_types)
def load_model():
    import onnxruntime as ort

    return ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])


# --------------------------------------------------------------------------- #
# Ground truth (one-hot per-subword BIO labels, [4096, 7] — aligned to the logits)
# --------------------------------------------------------------------------- #
@tensorleap_gt_encoder(name="ner_labels")
def ner_labels_gt(sample_id: str, preprocess: PreprocessResponse) -> np.ndarray:
    labels = preprocess.data[sample_id]["labels"]
    onehot = np.zeros((WINDOW_SIZE, NUM_LABELS), dtype=np.float32)
    onehot[np.arange(WINDOW_SIZE), labels] = 1.0
    return onehot


@tensorleap_gt_encoder(name="token_mask")
def token_mask_gt(sample_id: str, preprocess: PreprocessResponse) -> np.ndarray:
    return preprocess.data[sample_id]["attention_mask"].astype(np.float32)


# --------------------------------------------------------------------------- #
# Custom loss (per-sample masked softmax cross-entropy; batched in -> 1D out)
# --------------------------------------------------------------------------- #
@tensorleap_custom_loss("token_ce_loss")
def token_ce_loss(prediction: np.ndarray, ner_labels: np.ndarray,
                  token_mask: np.ndarray) -> np.ndarray:
    # prediction [B,4096,7] logits, ner_labels [B,4096,7] one-hot, token_mask [B,4096]
    z = prediction - prediction.max(axis=-1, keepdims=True)
    log_prob = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))  # [B,4096,7]
    ce = -(ner_labels * log_prob).sum(axis=-1)                    # [B,4096]
    mask = (token_mask > 0.5).astype(np.float32)                 # ignore padding
    per_sample = (ce * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1.0, None)
    return per_sample.astype(np.float32)                          # [B]


# --------------------------------------------------------------------------- #
# Custom metric (per-sample token accuracy over real, non-pad tokens)
# --------------------------------------------------------------------------- #
@tensorleap_custom_metric("token_accuracy", direction=MetricDirection.Upward)
def token_accuracy(prediction: np.ndarray, ner_labels: np.ndarray,
                   token_mask: np.ndarray) -> np.ndarray:
    pred = prediction.argmax(axis=-1)             # [B,4096]
    gold = ner_labels.argmax(axis=-1)             # [B,4096]
    mask = token_mask > 0.5                       # [B,4096] ignore padding
    correct = ((pred == gold) & mask).sum(axis=1)
    total = np.clip(mask.sum(axis=1), 1, None)
    return (correct / total).astype(np.float32)   # [B]


# --------------------------------------------------------------------------- #
# Metadata (scalars for slicing/analysis: document, window, entity counts)
# --------------------------------------------------------------------------- #
@tensorleap_metadata("meta", {
    "doc_id": DatasetMetadataType.string,
    "window_index": DatasetMetadataType.int,
    "num_real_tokens": DatasetMetadataType.int,
    "num_words": DatasetMetadataType.int,
    "num_per": DatasetMetadataType.int,
    "num_gpe": DatasetMetadataType.int,
    "num_street": DatasetMetadataType.int,
    "has_entity": DatasetMetadataType.boolean,
    "all_caps": DatasetMetadataType.boolean,
})
def metadata(sample_id: str, preprocess: PreprocessResponse) -> dict:
    s = preprocess.data[sample_id]
    labels = s["labels"]
    starts = s["word_start_mask"] == 1

    def count(begin_label: str) -> int:
        return int(((labels == LABEL2ID[begin_label]) & starts).sum())

    n_per, n_gpe, n_street = count("B-PER"), count("B-GPE"), count("B-STREET")
    return {
        "doc_id": s["doc_id"],
        "window_index": int(s["window_index"]),
        "num_real_tokens": int(s["attention_mask"].sum()),
        "num_words": int(starts.sum()),
        "num_per": n_per,
        "num_gpe": n_gpe,
        "num_street": n_street,
        "has_entity": bool(n_per + n_gpe + n_street > 0),
        "all_caps": s["all_caps"],
    }


# --------------------------------------------------------------------------- #
# Visualizers (NER token highlighting; tokens read from the SamplePreprocess-
# Response so no tokenizer is needed at runtime)
# --------------------------------------------------------------------------- #
def _spr_sample(spr: SamplePreprocessResponse) -> dict:
    sid = spr.sample_ids
    if isinstance(sid, np.ndarray):
        sid = sid.reshape(-1)[0]
    return spr.preprocess_response.data[sid]


def _merge_to_words(tokens, label_ids, word_start, attention_mask):
    """Merge subword tokens back into human-readable words.

    Subwords are grouped by word boundary (word_start_mask): the SentencePiece
    prefix is stripped and continuation pieces are concatenated, so
    ['▁Respons', 'able'] -> 'Responsable'. Each word's label is its first
    subword's label (standard subword->word NER postprocessing). Special tokens
    and padding are dropped. Returns (words: List[str], mask: uint8[n_words]).
    """
    words, labels = [], []
    cur_text, cur_label, started = "", 0, False
    for tok, lab, ws, am in zip(tokens, label_ids, word_start, attention_mask):
        if am < 1 or tok in SPECIAL_TOKENS:
            continue
        piece = tok.replace(SUBWORD_PREFIX, "")
        if ws == 1 or not started:          # new word (or first content subword)
            if started and cur_text:
                words.append(cur_text)
                labels.append(cur_label)
            cur_text, cur_label, started = piece, int(lab), True
        else:                                # continuation subword
            cur_text += piece
    if started and cur_text:
        words.append(cur_text)
        labels.append(cur_label)
    return words, np.asarray(labels, dtype=np.uint8)


@tensorleap_custom_visualizer("ner_predicted", LeapDataType.TextMask)
def ner_predicted_viz(prediction: np.ndarray,
                      spr: SamplePreprocessResponse) -> LeapTextMask:
    s = _spr_sample(spr)
    if prediction.ndim == 3:        # drop batch dim if present ([B,4096,7] -> [4096,7])
        prediction = prediction[0]
    pred_ids = prediction.argmax(axis=-1)               # [4096] per-subword pred
    words, mask = _merge_to_words(s["tokens"], pred_ids,
                                  s["word_start_mask"], s["attention_mask"])
    return LeapTextMask(mask=mask, text=words, labels=LABELS)


@tensorleap_custom_visualizer("ner_ground_truth", LeapDataType.TextMask)
def ner_ground_truth_viz(spr: SamplePreprocessResponse) -> LeapTextMask:
    s = _spr_sample(spr)
    words, mask = _merge_to_words(s["tokens"], s["labels"],
                                  s["word_start_mask"], s["attention_mask"])
    return LeapTextMask(mask=mask, text=words, labels=LABELS)


# --------------------------------------------------------------------------- #
# Integration test (kept thin: only decorated calls + the ONNX inference)
# --------------------------------------------------------------------------- #
@tensorleap_integration_test()
def integration_test(sample_id: str, preprocess: PreprocessResponse):
    ids = input_ids_encoder(sample_id, preprocess)
    mask = attention_mask_encoder(sample_id, preprocess)
    gt = ner_labels_gt(sample_id, preprocess)
    token_mask = token_mask_gt(sample_id, preprocess)
    model = load_model()
    in0 = model.get_inputs()[0].name
    in1 = model.get_inputs()[1].name
    logits = model.run(None, {in0: ids, in1: mask})[0]
    token_ce_loss(logits, gt, token_mask)
    token_accuracy(logits, gt, token_mask)
    metadata(sample_id, preprocess)
    spr = SamplePreprocessResponse(sample_id, preprocess)
    ner_predicted_viz(logits, spr)
    ner_ground_truth_viz(spr)


if __name__ == "__main__":
    subsets = preprocess()
    for subset in subsets:
        print(f"{subset.state.value}: {len(subset.sample_ids)} samples "
              f"(cap REQUIRED_SAMPLES={REQUIRED_SAMPLES})")

    # Readability check: print the merged (human-readable) GT visualizer text
    val = next(s for s in subsets if s.state == DataStateType.validation)
    sid = next(s for s in val.sample_ids
               if (val.data[s]["labels"] > 0).any())  # a window with an entity
    viz = ner_ground_truth_viz(SamplePreprocessResponse(sid, val))
    print(f"\nGT visualizer for {sid}:")
    print("  text :", " ".join(viz.text))
    print("  tags :", " ".join(LABELS[m] for m in viz.mask))

    for subset in subsets:
        if subset.state not in (DataStateType.training, DataStateType.validation):
            continue
        for s in subset.sample_ids[:3]:
            integration_test(s, subset)
        print(f"ran integration_test on 3 {subset.state.value} samples")
