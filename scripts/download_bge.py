"""首次部署下载 BGE-base-zh-v1.5 的 ONNX 转换版，并校验文件。"""
import hashlib
from pathlib import Path

import requests

DEST = Path(__file__).resolve().parents[1] / "data/models/bge-base-zh-v1.5"
BASE = "https://huggingface.co/Xenova/bge-base-zh-v1.5/resolve/71e50dc531959f9e04ebf190ea25b00261a0a186/"
FILES = {
    "tokenizer.json": "7dfbf1966ebf99d471c3796e9b457329d2b2182b817e144f1e904b957745c839",
    "onnx/model.onnx": "5e5619f7cca7380b824d329c157dba10bee7cc00d0c139e82fdb7906051b8e4f",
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
