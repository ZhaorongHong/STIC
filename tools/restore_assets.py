"""Verify and extract the release assets into the repository."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Directory containing all release ZIP files."
    )
    args = parser.parse_args()
    assets = json.loads((root / "release_assets.json").read_text(encoding="utf-8"))
    for asset in assets:
        path = args.directory / asset["name"]
        if path.stat().st_size != asset["bytes"]:
            raise ValueError(f"Asset size mismatch: {path}")
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != asset["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                target = (root / item.filename).resolve()
                if not target.is_relative_to(root):
                    raise ValueError(f"Unsafe archive path: {item.filename}")
            archive.extractall(root)
        print(f"Restored {path.name}")


if __name__ == "__main__":
    main()
