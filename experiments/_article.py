"""Output of the article figures: one script per figure (fig01_... to fig08_...), numbers as in the article."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

from ._common import ROOT

sys.path.insert(0, str(ROOT / "tools"))
import q1_style as U  # noqa: E402

ARTICLE_DIR = ROOT / "results" / "figures"


def number_format(lang: str) -> Callable[[float], str]:
    """Plain number without trailing zeros."""
    return lambda v: f"{round(float(v), 10):g}"


def save_article_figure(fig: Any, stem: str, lang: str, sources: list[Path], key: dict[str, Any], script: str) -> None:
    ARTICLE_DIR.mkdir(parents=True, exist_ok=True)
    out = ARTICLE_DIR / f"{stem}_{lang}.png"
    U.save_figure(fig, str(out), sources=sources, key_numbers=key, script=script)
    print(f"written {out}")


def language(description: str) -> str:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--lang", choices=("en",), default="en")
    return parser.parse_args().lang
