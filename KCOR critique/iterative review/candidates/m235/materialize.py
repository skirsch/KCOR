"""Verify or materialize m235 using the frozen m206 edition and this overlay."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify == (args.destination is not None):
        parser.error("use --verify or specify a new destination")
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["overlay"].items():
        path = HERE / "overlay" / relative
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"m235 hash mismatch: {relative}")
    base = HERE.parent / manifest["inherits"] / "materialize.py"
    subprocess.run([sys.executable, str(base), "--verify" if args.verify else str(args.destination)], check=True)
    if args.destination is not None:
        for relative in manifest["overlay"]:
            destination = args.destination / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(HERE / "overlay" / relative, destination)
    print(f"Verified m235 overlay: {len(manifest['overlay'])} files")


if __name__ == "__main__":
    main()
