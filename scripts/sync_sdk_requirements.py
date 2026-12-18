#!/usr/bin/env python3
"""Sync the Cookbook's SDK requirements with the Python SDK release."""
import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENT = re.compile(r"\b(aperturedb(?:\[langchain\])?>=)\d+(?:\.\d+){2,3}(?=,<2\b)")


def sdk_version(source):
    version = source.read_text(encoding="utf-8").removesuffix("\n")
    part = r"(?:0|[1-9][0-9]*)"
    if not re.fullmatch(rf"{part}\.{part}\.{part}", version):
        raise ValueError(f"Expected a three-part SDK version (X.Y.Z) in {source}")
    return version


def sync(root, version, check):
    changed = []
    for path in [root / "README.md", *sorted((root / "notebooks").rglob("*.ipynb"))]:
        # Replace just the requirement text to preserve notebook formatting and outputs.
        before = path.read_bytes().decode()
        lines = before.splitlines(keepends=True)
        for index, line in enumerate(lines):
            if path.suffix == ".md" or "%pip install" in line:
                lines[index] = REQUIREMENT.sub(lambda m: m[1] + version, line)
        after = "".join(lines)
        if after != before:
            changed.append(path.relative_to(root))
            if not check:
                path.write_bytes(after.encode())
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-source", type=Path,
                        default=ROOT.parent / "aperturedb-python/VERSION",
                        help="SDK VERSION file in X.Y.Z format (default ../aperturedb-python/VERSION)")
    parser.add_argument("--check", action="store_true", help="Report stale requirements without editing")
    args = parser.parse_args()
    try:
        version = sdk_version(args.sdk_source)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    changed = sync(ROOT, version, args.check)
    print(f"SDK {version}")
    for path in changed:
        print("Stale" if args.check else "Updated", path)
    if args.check and changed:
        sys.exit("Run python3 scripts/sync_sdk_requirements.py and commit the changes.")


if __name__ == "__main__":
    main()
