"""首次部署下载 BGE-reranker-base INT8 的 ONNX 转换版，并校验文件。"""
import hashlib
from pathlib import Path

import requests

DEST = Path(__file__).resolve().parents[1] / "data/models/bge-reranker-base"
BASE = "https://huggingface.co/Xenova/bge-reranker-base/resolve/280bcc27a84e0b898c251e06fddb25171bd9b101/"
FILES = {
    "tokenizer.json": "48564c5c7d3fa64d85d95e65414a542385f88b0f128fd8d4163fd7a57f2be05c",
    "onnx/model_quantized.onnx": "dd98f3e67837d23210a6b7550c08cced4f61845b940ac45be3565840a10f3244",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = DEST / Path(name).name
        if not path.exists() or digest(path) != expected:
            tmp = path.with_suffix(".part")
            with requests.get(BASE + name, stream=True, timeout=60) as response:
                response.raise_for_status()
                with tmp.open("wb") as out:
                    for block in response.iter_content(1024**2):
                        out.write(block)
            if digest(tmp) != expected:
                raise RuntimeError(f"{name} 校验失败")
            tmp.replace(path)
        print(f"{name} SHA-256 OK")


if __name__ == "__main__":
    main()

