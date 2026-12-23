"""Find numbers in a text (report or article draft) that do not occur in the result JSON files.

Usage:
    python tools/check_numbers.py results/tables/tables.md [more files ...]
        [--json-dir results/json] [--source-dir results/figures] [--out report.md]

Numbers in the text are read in Uzbek and English writing: decimal comma or point, spaces as
thousands separators ("10 328,5"), signs (+, -, U+2212), "1,2·10⁻⁵", "1.2e-5", LaTeX
"1{,}2\\cdot10^{-5}". The values come from the JSON files whose names occur in the text
(result JSON and figure _source.json); if the text names none, from all of them (--all-json
forces all). A text number counts as FOUND when some JSON leaf value v agrees with it
at the precision it is written with: |x - v| <= half a unit of the last written digit.
Also tried: v*100 (percent), |v|, v/1000 and v*1000 (unit prefixes); with --scale k also v/k.
--also adds JSON files that the text does not name (e.g. an older copy of a result).
Integers <= 31 (list numbers, days of month, section and figure numbers) and integers
1900-2100 (years) are skipped, and so are numbers inside code spans, links and URLs. The result is a list per file: number, line, context.
A number that is not found is not necessarily wrong: it may be a derived value (difference,
ratio) or a hand-written input value; each one must be checked by a person.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
NUM = re.compile(
    r"(?<![\w.,])"
    r"(?P<sign>[+\-−])?"
    r"(?P<int>\d{1,3}(?:[  ]\d{3})+|\d+)"
    r"(?:(?:\{,\}|[.,])(?P<frac>\d+))?"
    r"(?:\s*(?:·|\\cdot|×|\\times)\s*10\s*(?:\^\{?(?P<exp1>[−\-+]?\d+)\}?|(?P<exp2>[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))"
    r"|[eE](?P<exp3>[+\-]?\d+))?"
)
CODE = re.compile(r"`[^`]*`|\]\([^)]*\)|https?://\S+")


def json_values(dirs: list[Path], pattern: str = "*.json") -> list[float]:
    values: list[float] = []

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, bool) or o is None:
            return
        elif isinstance(o, (int, float)) and math.isfinite(o):
            values.append(float(o))

    for d in dirs:
        for f in sorted(d.glob(pattern)):
            try:
                walk(json.loads(f.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
    return values


def named_files(text: str, dirs: list[Path], source_dir: Path) -> list[Path]:
    """JSON files (results and figure _source.json) whose file name occurs in the text."""
    out = []
    for d in dirs:
        for q in sorted(d.glob("*.json")):
            if re.search(rf"(?<![\w]){re.escape(q.stem)}(\.json|_source|\.png|`|\b)", text):
                out.append(q)
    for q in sorted(source_dir.glob("*_source.json")):
        fig = q.name[: -len("_source.json")]
        if re.search(rf"(?<![\w]){re.escape(fig)}(?![\w])", text):
            out.append(q)
    return out


def candidates(values: list[float], scales: tuple[float, ...] = ()) -> list[float]:
    out = set()
    for v in values:
        for w in (v, abs(v), 100.0 * v, 100.0 * abs(v), v / 1000.0, v * 1000.0):
            out.add(w)
        for k in scales:
            out.add(v / k)
            out.add(abs(v) / k)
    return sorted(out)


def parse(m: re.Match) -> tuple[float, float] | None:
    """Return (value, half unit of the last written digit)."""
    ip = re.sub(r"[  ]", "", m.group("int"))
    frac = m.group("frac") or ""
    exp = m.group("exp1") or m.group("exp3")
    if m.group("exp2"):
        exp = m.group("exp2").translate(SUP)
    e = int(exp.replace("−", "-")) if exp else 0
    x = float(f"{ip}.{frac}" if frac else ip) * 10.0 ** e
    half = 0.5 * 10.0 ** (e - len(frac))
    if m.group("sign") in ("-", "−"):
        x = -x
    return x, half


def found(x: float, half: float, cands: list[float]) -> bool:
    for target in (x, -x):
        lo, hi = target - half * (1 + 1e-9), target + half * (1 + 1e-9)
        i = bisect.bisect_left(cands, lo)
        if i < len(cands) and cands[i] <= hi:
            return True
    return False


def check(text: str, cands: list[float]) -> tuple[int, list[tuple[int, str, str]]]:
    missing = []
    checked = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        clean = CODE.sub(lambda m: " " * len(m.group(0)), line)
        # LaTeX commands: \cdot and \times become the plain signs (same length), others blanks,
        # so a number right after a command (\le5{,}4, \cdot1{,}4) is read whole
        clean = clean.replace("\\cdot", "·    ").replace("\\times", "×     ")
        clean = re.sub(r"\\[a-zA-Z]+", lambda m: " " * len(m.group(0)), clean)
        for m in NUM.finditer(clean):
            parsed = parse(m)
            if parsed is None:
                continue
            x, half = parsed
            if not m.group("frac") and not m.group("exp1") and not m.group("exp2") and not m.group("exp3"):
                if abs(x) <= 31 or 1900 <= abs(x) <= 2100:
                    continue
            checked += 1
            if not found(x, half, cands):
                a, b = max(0, m.start() - 30), min(len(line), m.end() + 30)
                missing.append((lineno, m.group(0).strip(), line[a:b].strip()))
    return checked, missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--json-dir", action="append", default=None)
    parser.add_argument("--source-dir", default=str(ROOT / "results" / "figures"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--all-json", action="store_true",
                        help="compare with all JSON files, not only those named in the text")
    parser.add_argument("--also", nargs="*", default=[],
                        help="extra JSON file names (in the JSON directory) added to the files named in the text")
    parser.add_argument("--scale", nargs="*", type=float, default=[],
                        help="extra unit factors k: v / k is also tried (e.g. 1e9 for a table in units of 1e9 kg)")
    args = parser.parse_args()
    dirs = [Path(d) for d in (args.json_dir or [str(ROOT / "results" / "json")])]
    lines = ["# check_numbers", ""]
    summary = []
    for f in args.files:
        p = Path(f)
        text = p.read_text(encoding="utf-8")
        scope = named_files(text, dirs, Path(args.source_dir)) if not args.all_json else []
        if scope:
            scope += [dirs[0] / n for n in args.also if dirs[0] / n not in scope]
        if scope:
            values = [v for q in scope for v in json_values([q.parent], q.name)]
            where = ", ".join(q.name for q in scope)
        else:
            values = json_values(dirs) + json_values([Path(args.source_dir)], "*_source.json")
            where = "all JSON files"
        cands = candidates(values, tuple(args.scale))
        checked, missing = check(text, cands)
        summary.append((p.name, checked, len(missing)))
        lines += [f"## {p.name}: {checked} numbers checked, {len(missing)} not found in JSON", "",
                  f"Compared with {len(values)} values from: {where}.", ""]
        if missing:
            lines += ["| Line | Number | Context |", "|---|---|---|"]
            lines += [f"| {n} | {num} | {ctx.replace('|', '/')} |" for n, num, ctx in missing]
            lines.append("")
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    for name, c, m in summary:
        print(f"{name}: {c} checked, {m} not found")


if __name__ == "__main__":
    main()
