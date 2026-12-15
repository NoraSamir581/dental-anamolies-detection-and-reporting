"""Split the float16 checkpoint into release-sized parts.

    python -m nlp.split_asset [--source FILE] [--out DIR] [--parts 4]

The publishing uplink used for this project cannot keep a single 219 MB upload open
long enough for GitHub to accept it (the request is closed after ~25-30 min), so the
release carries the checkpoint as four parts of ~54.7 MB. ``utils/weights.py``
downloads them individually, verifies each one, concatenates them and verifies the
assembled file.

The script prints the byte count and SHA-256 of every part plus the assembled file, so
``config.NLP_WEIGHTS_PARTS`` can be kept in sync. It never touches the source file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import config
from utils.io import sha256_file


def split(source: Path, out: Path, count: int = 4) -> dict:
    data = source.read_bytes()
    if not data:
        raise SystemExit(f"{source} is empty")
    out.mkdir(parents=True, exist_ok=True)

    chunk_size = len(data) // count + 1  # ceil, so the last part is smallest
    parts = []
    for index in range(count):
        chunk = data[index * chunk_size:(index + 1) * chunk_size]
        if not chunk:
            raise SystemExit(f"{source} is too small to split into {count} parts")
        path = out / f"{source.name}.part{index}"
        path.write_bytes(chunk)
        parts.append({"name": path.name, "bytes": len(chunk),
                      "sha256": sha256_file(path)})

    return {
        "source": str(source),
        "out": str(out),
        "assembled_bytes": len(data),
        "assembled_sha256": sha256_file(source),
        "parts": parts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split the NLP checkpoint into release parts.")
    parser.add_argument("--source", default=str(config.ARTIFACTS_DIR / "nlp" / "model_fp16"
                                               / "model.safetensors"))
    parser.add_argument("--out", default=str(config.ARTIFACTS_DIR / "nlp" / "model_fp16"
                                             / "parts"))
    parser.add_argument("--parts", type=int, default=4)
    args = parser.parse_args(argv)

    source = Path(args.source)
    if not source.exists():
        print(f"No checkpoint at {source}. Run `python -m nlp.export_fp16` first.",
              file=sys.stderr)
        return 2

    report = split(source, Path(args.out), args.parts)
    print(json.dumps(report, indent=2))

    print("\nconfig.py snippet:\n")
    print("NLP_WEIGHTS_PARTS = (")
    for part in report["parts"]:
        print(f'    {{"name": "{part["name"]}", "bytes": {part["bytes"]},')
        print(f'     "sha256": "{part["sha256"]}"}},')
    print(")")
    print(f'NLP_WEIGHTS_SHA256 = "{report["assembled_sha256"]}"')
    print(f'NLP_WEIGHTS_BYTES = {report["assembled_bytes"]}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
