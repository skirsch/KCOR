"""Verify or materialize the m200 review edition in a new directory."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


HERE = Path(__file__).resolve().parent
CHECKOUT = HERE.parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path, help="New output directory")
    parser.add_argument("--verify", action="store_true", help="Verify sources without copying")
    args = parser.parse_args()
    if args.verify and args.destination is not None:
        parser.error("use --verify or supply a destination")
    if not args.verify and args.destination is None:
        parser.error("supply a destination or use --verify")
    if args.destination is not None and args.destination.exists():
        parser.error("the destination must be a new directory")

    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    preceding = HERE.parent / manifest["inherits"]
    inherited_manifest = json.loads((preceding / "manifest.json").read_text(encoding="utf-8"))
    revised_paths = set(manifest["overlay"])
    inherited_paths = set(inherited_manifest["overlay"])
    sources = {}
    problems = []
    for relative_path, expected in manifest["files"].items():
        if relative_path in revised_paths:
            source = HERE / "overlay" / relative_path
        elif relative_path in inherited_paths:
            source = preceding / "overlay" / relative_path
        else:
            source = CHECKOUT / relative_path
        if not source.is_file():
            problems.append(f"missing: {relative_path}")
            continue
        with source.open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != expected:
            problems.append(f"hash mismatch: {relative_path}")
        sources[relative_path] = source

    if problems:
        raise SystemExit(
            "Frozen source verification failed. Check that Git LFS files are present.\n"
            + "\n".join(problems)
        )
    print(f"Verified {len(sources)} frozen {manifest['candidate']} files")
    if args.destination is not None:
        args.destination.mkdir(parents=True)
        for relative_path, source in sources.items():
            destination = args.destination / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        print(f"Materialized {manifest['candidate']} at {args.destination.resolve()}")


if __name__ == "__main__":
    main()
