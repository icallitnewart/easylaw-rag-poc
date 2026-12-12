# 출처: ai15-student-demos/demos/week-02-tuesday-pdf-rag/models.py (E5·BGE ONNX 실행)
import json
import subprocess
from pathlib import Path
from urllib.request import urlretrieve

import sqlite_vec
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


def embed(texts):
    return [sqlite_vec.serialize_float32(row) for row in infer("e5", texts)]


def rerank(question_passage_pairs):
    return infer("bge", question_passage_pairs)
