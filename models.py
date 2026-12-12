# 출처: ai15-student-demos/demos/week-02-tuesday-pdf-rag/models.py (E5·BGE ONNX 실행)
# 바꾼 점: 내려받은 모델의 SHA-256 확인, 모델 폴더를 MODEL_DIR로 지정(Vercel은 /tmp만 쓰기 가능),
#          E5는 Python onnxruntime으로 같은 프로세스에서 실행(세션 재사용). BGE는 그대로 node(infer.cjs).
import hashlib
import json
import math
import os
import struct
import subprocess
from functools import lru_cache
from pathlib import Path
from urllib.request import urlretrieve

from tokenizers import Tokenizer

MODEL_DIR = Path(os.environ.get("MODEL_DIR") or Path(__file__).with_name(".models"))
MODELS = {
    "e5": ("Xenova/multilingual-e5-small", "761b726dd34fb83930e26aab4e9ac3899aa1fa78"),
    "bge": ("onnx-community/bge-reranker-v2-m3-ONNX", "6f5ff65298512715a1e669753bc754d2bc8f367b"),
}
# 고정 revision의 파일 해시 (Hugging Face에 공개된 값과 대조해 둔 것)
SHA256 = {
    "e5.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "e5.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
    "bge.json": "8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3",
    "bge.onnx": "912fc1215c2dbff6499700534bd8d31253af01573861abbfc43afd1fab6cce5d",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_file(name, remote_path, extension):
    path = MODEL_DIR / f"{name}.{extension}"
    if not path.is_file():
        repo, revision = MODELS[name]
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        print(f"{repo} / {remote_path} 내려받는 중", flush=True)
        partial = path.with_suffix(f".{extension}.part")
        urlretrieve(f"https://huggingface.co/{repo}/resolve/{revision}/{remote_path}", partial)
        digest = sha256(partial)
        if digest != SHA256[path.name]:
            partial.unlink()
            raise RuntimeError(f"{path.name} 해시가 다릅니다: {digest}")
        partial.replace(path)
    return path


@lru_cache(maxsize=2)
def tokenizer(name):
    tok = Tokenizer.from_file(str(model_file(name, "tokenizer.json", "json")))
    tok.enable_truncation(max_length=384)
    tok.enable_padding(pad_id=tok.token_to_id("<pad>"))
    return tok


@lru_cache(maxsize=1)
def e5_session():
    import onnxruntime as ort

    return ort.InferenceSession(str(model_file("e5", "onnx/model_quantized.onnx", "onnx")),
                                providers=["CPUExecutionProvider"])


def e5_vectors(texts, batch_size=16):
    """E5 임베딩: 패딩을 뺀 토큰 벡터를 합친 뒤 길이 1로 정규화 (infer.cjs의 e5 처리와 같음)."""
    import numpy as np

    session = e5_session()
    names = {i.name for i in session.get_inputs()}
    out = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer("e5").encode_batch(texts[start:start + batch_size])
        feeds = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64),
        }
        hidden = session.run(None, {k: v for k, v in feeds.items() if k in names})[0]
        mask = feeds["attention_mask"][:, :, None].astype(np.float64)
        pooled = (hidden.astype(np.float64) * mask).sum(axis=1)
        pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
        out.extend(pooled.tolist())
    return out


def infer(name, inputs):
    model = model_file(name, "onnx/model_quantized.onnx", "onnx")
    encodings = tokenizer(name).encode_batch(inputs)
    tensors = {
        "input_ids": [item.ids for item in encodings],
        "attention_mask": [item.attention_mask for item in encodings],
        "token_type_ids": [item.type_ids for item in encodings],
    }
    result = subprocess.run(
        ["node", str(Path(__file__).with_name("infer.cjs")), name, str(model)],
        input=json.dumps(tensors), stdout=subprocess.PIPE, encoding="utf-8", check=True,
    )
    return json.loads(result.stdout)


def to_blob(vector):
    """벡터를 SQLite BLOB으로 저장할 float32 바이트로 바꿉니다 (sqlite_vec.serialize_float32와 같은 형식)."""
    return struct.pack(f"<{len(vector)}f", *vector)


def from_blob(blob):
    return struct.unpack(f"<{len(blob) // 4}f", blob)


def cosine_distance(a, b):
    """1 - 코사인 유사도. E5 출력은 길이 1로 정규화되어 있지만 저장 오차를 고려해 다시 나눕니다."""
    dot = sum(x * y for x, y in zip(a, b))
    return 1 - dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def embed(texts):
    # 이 맥의 Python sqlite3는 확장 로딩을 지원하지 않아 sqlite-vec 대신 struct로 직렬화합니다.
    return [to_blob(row) for row in e5_vectors(texts)]


def rerank(question_passage_pairs):
    return infer("bge", question_passage_pairs)
