"""Print aggregate SHA-256 digests of the extracted benchmark inputs."""

import argparse
import hashlib
from pathlib import Path


def digest(folder, suffixes):
    files = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in suffixes),
        key=lambda p: p.name,
    )
    if not files:
        raise ValueError(f"No matching files in {folder}")
    tree = hashlib.sha256()
    for path in files:
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        tree.update(f"{checksum}  {path.name}\n".encode())
    return tree.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("hc18", "hip", "hk"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    for name, folder in vars(args).items():
        suffixes = {".png"} if name == "hc18" else {".png", ".json"}
        print(f"{digest(folder, suffixes)}  {name}")
