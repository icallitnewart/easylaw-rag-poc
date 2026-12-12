# 출처: ai15-student-demos/demos/week-02-tuesday-pdf-rag/models.py (E5·BGE ONNX 실행)
import json
import math
import struct
import subprocess
from pathlib import Path
from urllib.request import urlretrieve

from tokenizers import Tokenizer

MODEL_DIR = Path(__file__).with_name(".models")
MODELS = {
    "e5": ("Xenova/multilingual-e5-small", "761b726dd34fb83930e26aab4e9ac3899aa1fa78"),
    "bge": ("onnx-community/bge-reranker-v2-m3-ONNX", "6f5ff65298512715a1e669753bc754d2bc8f367b"),
}


def model_file(name, remote_path, extension):
    path = MODEL_DIR / f"{name}.{extension}"
    if not path.is_file():
        repo, revision = MODELS[name]
        MODEL_DIR.mkdir(exist_ok=True)
        print(f"{repo} / {remote_path} 내려받는 중", flush=True)
        partial = path.with_suffix(f".{extension}.part")
        urlretrieve(f"https://huggingface.co/{repo}/resolve/{revision}/{remote_path}", partial)
        partial.replace(path)
    return path


def infer(name, inputs):
    tokenizer = Tokenizer.from_file(str(model_file(name, "tokenizer.json", "json")))
    tokenizer.enable_truncation(max_length=384)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"))
    model = model_file(name, "onnx/model_quantized.onnx", "onnx")
    encodings = tokenizer.encode_batch(inputs)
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
    return [to_blob(row) for row in infer("e5", texts)]


def rerank(question_passage_pairs):
    return infer("bge", question_passage_pairs)
