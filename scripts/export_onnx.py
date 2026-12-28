"""Export a trained checkpoint to a float32-input ONNX model.

    poetry run python scripts/export_onnx.py [checkpoint_dir]

Produces ``config.MODEL_PATH`` with its weights in ``MODEL_PATH + ".data"``, and one
``.tar`` holding both, which is what ``leap push -m`` takes:
  inputs : input_ids [1, 4096] float32, attention_mask [1, 4096] float32
  output : logits [1, 4096, NUM_LABELS] float32
Batch size and sequence length are fixed: a traced Longformer runs only at the
batch size it was traced with.
"""

import os
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import onnx  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoModelForTokenClassification  # noqa: E402
from transformers.models.longformer.modeling_longformer import (  # noqa: E402
    LongformerSelfAttention,
)

from ner_roberta.config import MODEL_PATH, NUM_LABELS, WINDOW_SIZE  # noqa: E402
from ner_roberta.model import Float32Wrapper  # noqa: E402


# Longformer's sliding-window attention, rewritten for export. The library version
# relies on as_strided, which exports to wrong values, and on in-place slice writes,
# which ONNX Runtime expands to 12 GB of constants when it loads the model. These two
# return the same tensors from slice, concat and gather.
def _windows(x, size, step):
    starts = torch.arange(0, x.size(1) - size + 1, step)
    return x[:, starts[:, None] + torch.arange(size)]


def query_key_matmul(self, query, key, w):
    batch, seq, heads, dim = query.size()
    query, key = (_windows(x.transpose(1, 2).reshape(batch * heads, seq, dim), 2 * w, w)
                  for x in (query, key))
    diag = self._pad_and_transpose_last_two_dims(
        torch.einsum("bcxd,bcyd->bcxy", query, key), padding=(0, 0, 0, 1))
    offset = torch.arange(w)[:, None] + torch.arange(w + 1)
    first = F.pad(diag[:, :1, :w - 1, 1 - w:], (1, 0, 1, 0))
    first = first.masked_fill(offset[:, :w] < w, -float("inf"))
    last = diag[:, -1:, w:, :w + 1].masked_fill(offset >= w, -float("inf"))
    lower = torch.cat([first, diag[:, :, -(w + 1):-1, w + 1:]], dim=1)
    upper = torch.cat([diag[:, :, :w, :w + 1], last], dim=1)
    scores = torch.cat([lower, upper], dim=-1)
    return scores.view(batch, heads, seq, 2 * w + 1).transpose(2, 1)


def attn_probs_value_matmul(self, attn_probs, value, w):
    batch, seq, heads, dim = value.size()
    probs = self._pad_and_diagonalize(
        attn_probs.transpose(1, 2).reshape(batch * heads, seq // w, w, 2 * w + 1))
    value = F.pad(value.transpose(1, 2).reshape(batch * heads, seq, dim),
                  (0, 0, w, w), value=-1)
    context = torch.einsum("bcwd,bcdh->bcwh", probs, _windows(value, 3 * w, w))
    return context.view(batch, heads, seq, dim).transpose(1, 2)


def main(ckpt: str = "checkpoints", out: str = MODEL_PATH) -> None:
    model = AutoModelForTokenClassification.from_pretrained(ckpt).eval()
    LongformerSelfAttention._sliding_chunks_query_key_matmul = query_key_matmul
    LongformerSelfAttention._sliding_chunks_matmul_attn_probs_value = attn_probs_value_matmul
    wrapper = Float32Wrapper(model).eval()

    os.makedirs(os.path.dirname(out), exist_ok=True)
    dummy_ids = torch.zeros(1, WINDOW_SIZE, dtype=torch.float32)
    dummy_mask = torch.ones(1, WINDOW_SIZE, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        out,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        opset_version=14,
        dynamo=False,
    )
    data_name = os.path.basename(out) + ".data"
    onnx.save(onnx.load(out), out, save_as_external_data=True,
              all_tensors_to_one_file=True, location=data_name)
    tar_path = os.path.splitext(out)[0] + ".tar"
    with tarfile.open(tar_path, "w") as tar:
        tar.add(out, arcname=os.path.basename(out))
        tar.add(out + ".data", arcname=data_name)
    print(f"exported -> {out}, {tar_path}")

    import onnxruntime as ort

    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    print("inputs :", [(i.name, i.type, i.shape) for i in sess.get_inputs()])
    print("outputs:", [(o.name, o.type, o.shape) for o in sess.get_outputs()])
    logits = sess.run(None, {
        "input_ids": dummy_ids.numpy(),
        "attention_mask": dummy_mask.numpy(),
    })[0]
    print(f"onnx logits shape={logits.shape} dtype={logits.dtype} "
          f"(expected (1, {WINDOW_SIZE}, {NUM_LABELS}))")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "checkpoints")
