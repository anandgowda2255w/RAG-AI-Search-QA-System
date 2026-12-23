"""Two small open models on the CPU through ONNX Runtime. Nothing is sent anywhere.

    pip install -r requirements-local.txt
    python -m rag.models.local          # downloads both once, about 270 MB, into MODEL_DIR

* intfloat/multilingual-e5-small (MIT): turns a text into a vector, so similar meanings are close together.
* cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (Apache 2.0): reads a question and a passage together and scores
  how well the passage answers it.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..config import env

# Pinned revisions: a changed file on the hub can't change the answers
MODELS = {
    "embed": dict(
        repo="intfloat/multilingual-e5-small",
        revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        weights="onnx/model_qint8_avx512_vnni.onnx",
        tokenizer="onnx/tokenizer.json",
    ),
    "rank": dict(
        repo="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        revision="1427fd652930e4ba29e8149678df786c240d8825",
        weights="onnx/model_quint8_avx2.onnx",
        tokenizer="tokenizer.json",
    ),
}
MAX_TOKENS, BATCH = 512, 16


def folder(kind: str) -> Path:
    override = env({"embed": "EMBED_PATH", "rank": "RERANK_PATH"}[kind])
    return Path(override) if override else Path(env("MODEL_DIR", "models")) / MODELS[kind]["repo"].split("/")[1]


def installed(kind: str) -> bool:
    return all((folder(kind) / MODELS[kind][part]).is_file() for part in ("weights", "tokenizer"))


@lru_cache(maxsize=2)
def _load(weights: str, tokenizer: str):
    import onnxruntime
    from tokenizers import Tokenizer

    encoder = Tokenizer.from_file(tokenizer)
    padding = encoder.token_to_id("<pad>")
    encoder.enable_truncation(MAX_TOKENS)
    encoder.enable_padding(pad_id=padding, pad_token="<pad>")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = int(env("LOCAL_MODEL_THREADS", "4"))
    session = onnxruntime.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
    return encoder, session, {i.name for i in session.get_inputs()}


def _run(kind: str, items: list) -> list[tuple[np.ndarray, np.ndarray]]:
    if not installed(kind):
        raise OSError(f"{MODELS[kind]['repo']} is not downloaded. Run python -m rag.models.local")
    path = folder(kind)
    encoder, session, names = _load(
        str(path / MODELS[kind]["weights"]), str(path / MODELS[kind]["tokenizer"])
    )
    results = []
    for start in range(0, len(items), BATCH):
        encoded = encoder.encode_batch(items[start : start + BATCH])
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        output = session.run(None, {k: v for k, v in inputs.items() if k in names})[0]
        results.append((output, mask))
    return results


def encode(texts: list, query: bool = False, rank: bool = False) -> np.ndarray:
    """Unit vectors for texts, or with ``rank`` one relevance score per (question, passage) pair."""
    if rank:
        if not texts:
            return np.zeros(0, dtype=np.float32)
        scores = [output.reshape(len(mask), -1)[:, 0] for output, mask in _run("rank", texts)]
        return np.concatenate(scores)
    prefix = "query: " if query else "passage: "  # E5 was trained with these
    vectors = []
    for output, mask in _run("embed", [prefix + t for t in texts]):
        weights = mask[..., None]
        vectors.append((output * weights).sum(axis=1) / weights.sum(axis=1))
    vectors = np.concatenate(vectors).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def download() -> None:
    from huggingface_hub import hf_hub_download

    for kind, model in MODELS.items():
        for part in ("weights", "tokenizer"):
            print(hf_hub_download(model["repo"], model[part], revision=model["revision"], local_dir=folder(kind)))
    print(json.dumps({kind: installed(kind) for kind in MODELS}))


if __name__ == "__main__":
    download()
