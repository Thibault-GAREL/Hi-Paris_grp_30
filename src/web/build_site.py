# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Copy the results of the latest LLM vocabulary run into the web page.

Usage, from the project root:

    python -m src.web.build_site                                       # latest run
    python -m src.web.build_site --run llm-vocab_run-03_date-2026-11-28  # a given run

Writes two files in web/data/:
    - llm_vocab.json, the readable copy (also used by `python -m src.web.show`),
    - llm_vocab.js, the same data assigned to `window.LLM_VOCAB`, so the page also
      works when opened straight from the disk (file://), where browsers block fetch().

Only aggregates are copied (rates per year and per half-year, test statistics,
discovered words). No speech text and no name ever reach the page.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from src.config import PROJECT_ROOT

RESULTS_ROOT = PROJECT_ROOT / "outputs" / "results"
WEB_DATA_DIR = PROJECT_ROOT / "web" / "data"
RUN_PATTERN = re.compile(r"^llm-vocab_run-(\d+)_date-")


def latest_run(results_root: Path = RESULTS_ROOT) -> Path:
    """Folder of the most recent LLM vocabulary run that produced `web_data.json`."""
    runs = []
    for folder in results_root.iterdir():
        match = RUN_PATTERN.match(folder.name)
        if folder.is_dir() and match and (folder / "web_data.json").is_file():
            runs.append((int(match.group(1)), folder))
    if not runs:
        raise FileNotFoundError(
            "no LLM vocabulary run found, launch `python -m src.analysis.run_llm_vocabulary` first"
        )
    return max(runs)[1]


def _round(value):
    """Keep 6 significant digits, enough for any chart and 40 % lighter."""
    if isinstance(value, float):
        return float(f"{value:.6g}")
    if isinstance(value, list):
        return [_round(item) for item in value]
    if isinstance(value, dict):
        return {key: _round(item) for key, item in value.items()}
    return value


def build(run_dir: Path) -> list[Path]:
    """Write web/data/llm_vocab.json and web/data/llm_vocab.js from one run folder."""
    data = json.loads((run_dir / "web_data.json").read_text(encoding="utf-8"))
    data["run"] = run_dir.name
    text = json.dumps(_round(data), ensure_ascii=False, separators=(",", ":"))

    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    json_path = WEB_DATA_DIR / "llm_vocab.json"
    js_path = WEB_DATA_DIR / "llm_vocab.js"
    json_path.write_text(text, encoding="utf-8")
    js_path.write_text(f"window.LLM_VOCAB = {text};\n", encoding="utf-8")
    return [json_path, js_path]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Copy the latest study results into web/data/.")
    parser.add_argument("--run", help="run folder name in outputs/results/ (default: the latest one)")
    args = parser.parse_args(argv)

    run_dir = RESULTS_ROOT / args.run if args.run else latest_run()
    for path in build(run_dir):
        print(f"written  : {path.relative_to(PROJECT_ROOT)} ({path.stat().st_size / 1024:.0f} Ko)")
    print(f"source   : outputs/results/{run_dir.name}")
    print("open     : web/index.html in a browser")


if __name__ == "__main__":
    main()
