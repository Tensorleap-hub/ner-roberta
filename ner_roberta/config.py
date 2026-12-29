"""Central, dependency-light configuration for the NER pipeline.

This module is imported by ``leap_integration.py`` at platform-parse time, so it
must stay import-light: standard library + (optionally) numpy only. Do NOT import
torch / transformers / datasets here.
"""

import os

# --- Paths -----------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_THIS_DIR)

# The processed dataset (4 MB) is bundled with the code: every platform worker runs
# preprocess() itself, and one failed download there loses all the samples that
# worker takes. NER_DATASET_DIR reads it from another folder instead.
DATASET_DIR = os.path.join(
    os.environ.get(
        "NER_DATASET_DIR",
        os.path.join(REPO_ROOT, "data"),
    ),
    "longformer-4096",
)

# The ONNX model is uploaded to the platform SEPARATELY (not bundled, not in the
# data volume). This path is only used for local runs / the integration test.
MODEL_PATH = os.environ.get(
    "NER_MODEL_PATH",
    os.path.join(REPO_ROOT, "model", "longformer_large_4096.onnx"),
)

# --- Base model ------------------------------------------------------------
BASE_MODEL = "allenai/longformer-large-4096"

# --- Label scheme (BIO over 3 entity classes) ------------------------------
ENTITY_CLASSES = ["PER", "GPE", "STREET"]

# BIO label list. Order is FIXED and must match the trained model's output axis.
LABELS = [
    "O",
    "B-PER", "I-PER",
    "B-GPE", "I-GPE",
    "B-STREET", "I-STREET",
]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}
NUM_LABELS = len(LABELS)  # 7
O_ID = LABEL2ID["O"]

# --- MEDDOCAN entity-type -> our 3 classes ---------------------------------
# MEDDOCAN ships ~21 PHI types; we keep only those that map cleanly to
# PER / GPE / STREET and drop the rest (per the task spec). Adjust freely.
MEDDOCAN_TYPE_MAP = {
    # person names
    "NOMBRE_SUJETO_ASISTENCIA": "PER",
    "NOMBRE_PERSONAL_SANITARIO": "PER",
    # geo-political entities
    "TERRITORIO": "GPE",
    "PAIS": "GPE",
    # street / address
    "CALLE": "STREET",
}

# --- Windowing / model I/O -------------------------------------------------
# WINDOW_SIZE is the model's fixed sequence length (the ONNX input is [1, 4096]),
# INCLUDING the two special tokens (<s> ... </s>). Each sample is one document
# followed by the next documents of the split, cut at CONTENT_SIZE, so the stride
# equals the content size: one window per sample.
WINDOW_SIZE = 4096
CONTENT_SIZE = WINDOW_SIZE - 2  # 4094
WINDOW_STRIDE = CONTENT_SIZE

# Every ALL_CAPS_EVERY-th sample is written like a plain-text export of an old
# hospital system: capitals, no punctuation. The model was not trained on such
# text and fails on it, which gives the analysis a real failure mode to find.
ALL_CAPS_EVERY = 10

# Sentinel for "no word" positions (special tokens / padding) in word_ids.
NO_WORD = -1

# --- Sample cap ------------------------------------------------------------
# Upper bound on samples per split. preprocess() exposes
# min(REQUIRED_SAMPLES, real_length) sample_ids (the effective dataset length).
# Raise/lower to trade analysis coverage against eval time.
REQUIRED_SAMPLES = 1000

# --- Display (visualizers) -------------------------------------------------
# XLM-R SentencePiece word-boundary marker, and special tokens hidden when
# rendering human-readable text in the NER visualizers.
SUBWORD_PREFIX = "▁"  # '▁'
SPECIAL_TOKENS = ("<s>", "</s>", "<pad>")
