"""Write every result JSON to CSV without losing values.

Usage: python tools/json_to_csv.py [json_dir] [--out results/csv/json]

For each file results/json/<file>.json:
- top-level scalars go to <file>__scalars.csv;
- every other top-level entry <part> goes to <file>__<part>.csv.
Each CSV row is (key, value): key is the full JSON path (dots for dict keys, [i] for list
indices), value is the leaf value as written by json (repr of floats keeps all digits).
So every number in a JSON file can be found in exactly one CSV row together with its key.
JSON null is written as an empty cell; empty lists/dicts as [] / {}.
The older tools/json_csv.py (wide tables) is kept unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def leaves(obj, path: str = ""):
    """Yield (path, value) for every leaf of a JSON object."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from leaves(value, f"{path}.{key}" if path else str(key))
    elif isinstance(obj, list):
        if not obj:
            yield path, "[]"
        for i, value in enumerate(obj):
            yield from leaves(value, f"{path}[{i}]")
    else:
        yield path, obj


def safe(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.\-]+", "_", name)[:80]


def write(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "value"])
        for key, value in rows:
            w.writerow([key, "" if value is None else (repr(value) if isinstance(value, float) else value)])
            n += 1
    return n


def convert(src: Path, out: Path) -> list[tuple[Path, int]]:
    data = json.loads(src.read_text(encoding="utf-8"))
    stem = src.stem
    written = []
    if not isinstance(data, dict):
        data = {"root": data}
    scalars = [(k, v) for k, v in data.items() if not isinstance(v, (dict, list))]
    if scalars:
        p = out / f"{stem}__scalars.csv"
        written.append((p, write(p, scalars)))
    for key, value in data.items():
        if isinstance(value, (dict, list)):
            p = out / f"{stem}__{safe(key)}.csv"
            written.append((p, write(p, leaves(value, key))))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("json_dir", nargs="?", default=str(ROOT / "results" / "json"))
    parser.add_argument("--out", default=str(ROOT / "results/csv" / "json"))
    args = parser.parse_args()
    out = Path(args.out)
    total_files = total_rows = 0
    for src in sorted(Path(args.json_dir).glob("*.json")):
        for p, n in convert(src, out):
            total_files += 1
            total_rows += n
        print("CSV:", src.name)
    print(f"{total_files} CSV files, {total_rows} rows -> {out}")


if __name__ == "__main__":
    main()
