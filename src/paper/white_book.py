# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Build the one-page White Book (PDF) from the results of the LLM vocabulary study.

Every number of the page comes from the latest run (marker_excess.csv, excess words,
marker index by half-year): the template `paper/white_book/white_book.html` only holds
`{{name}}` placeholders, and the chart is drawn here as an inline SVG.

Usage, from the project root (basic_env is enough, no PyTorch needed):

    python -m src.paper.white_book

Output: paper/white_book/White_Book_Team_Stonks.pdf (exactly one A4 page, checked).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "paper" / "white_book" / "white_book.html"
BUILD = ROOT / "build" / "white_book"
PDF = ROOT / "paper" / "white_book" / "White_Book_Team_Stonks.pdf"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

COLORS = {"us_congress": "#338ced", "assemblee": "#e76624", "senat": "#00a888"}
LABELS = {"us_congress": "US Congress", "assemblee": "Assemblée", "senat": "Sénat"}
CONTROLS = ["uk_commons", "italia"]
CHATGPT = 2022 + 334 / 365  # 30 Nov 2022
OPEN_YEAR = 2025  # last full year of the UK and Italian open data


def latest_run() -> Path:
    runs = sorted((ROOT / "outputs" / "results").glob("llm-vocab_run-*"))
    if not runs:
        raise FileNotFoundError("no llm-vocab run in outputs/results, run python -m src.analysis.run_llm_vocabulary")
    return runs[-1]


def pct(ratio: float) -> str:
    """+140% style, with a true minus sign."""
    value = round((ratio - 1) * 100)
    if value == 0:
        return "±0%"
    return f"+{value}%" if value > 0 else f"\u2212{abs(value)}%"


def z(value: float) -> str:
    text = f"{value:.1f}"
    return text.replace("-", "\u2212")


def numbers(run: Path) -> dict[str, str]:
    """Every figure quoted in the page, read from the run files."""
    excess = pd.read_csv(run / "marker_excess.csv")
    index = pd.read_csv(run / "marker_index_by_half_year.csv")

    def row(test: str, source: str, year: int) -> pd.Series:
        hit = excess[(excess["test"] == test) & (excess["source"] == source) & (excess["year"] == year)]
        return hit.iloc[0]

    us, us_dedup = row("real", "us_congress", 2024), row("real_dedup", "us_congress", 2024)
    an, senat = row("real", "assemblee", 2024), row("real", "senat", 2025)
    uk, it = row("placebo", "uk_commons", 2017), row("placebo", "italia", 2017)
    # UK and Italy rebuilt from open data up to 2026 (src/data/open_data.py)
    uk_open, it_open = row("real", "uk_open", OPEN_YEAR), row("real", "italia_open", OPEN_YEAR)
    us_half = index[index["source"] == "us_congress"].set_index("period")["index"]

    words = pd.read_csv(run / "excess_words_us_congress.csv")
    words = words[words["replicated"]].sort_values("gap", ascending=False).head(8)
    chips = "".join(
        f'<span class="chip{" lit" if lit else ""}">{w} <b>×{r:.1f}</b></span>'
        for w, r, lit in zip(words["word"], words["ratio"], words["literature"])
    )
    return {
        "n_speeches": f"{int(index['n_speeches'].sum()):,}",
        "us_pct": pct(us["rate_ratio"]),
        "us_z": z(us["rate_z"]),
        "us_dedup_pct": pct(us_dedup["rate_ratio"]),
        "us_dedup_z": z(us_dedup["rate_z"]),
        "us_share": f"{us['share_observed']:.1%}",
        "us_share_expected": f"{us['share_expected']:.1%}",
        "an_pct": pct(an["rate_ratio"]),
        "an_z": z(an["rate_z"]),
        "senat_pct": pct(senat["rate_ratio"]),
        "senat_z": z(senat["rate_z"]),
        "uk_pct": pct(uk["rate_ratio"]),
        "uk_z": z(uk["rate_z"]),
        "it_pct": pct(it["rate_ratio"]),
        "it_z": z(it["rate_z"]),
        "open_year": str(OPEN_YEAR),
        "uk_open_pct": pct(uk_open["rate_ratio"]),
        "uk_open_z": z(uk_open["rate_z"]),
        "it_open_pct": pct(it_open["rate_ratio"]),
        "it_open_z": z(it_open["rate_z"]),
        "us_peak": f"{us_half['2024-H1']:.0f}",
        "us_last": f"{us_half['2024-H2']:.0f}",
        "us_words": chips,
    }


def chart(run: Path) -> str:
    """AI vocabulary index by half-year: three chambers with ChatGPT, the no-ChatGPT noise band."""
    index = pd.read_csv(run / "marker_index_by_half_year.csv")
    W, H = 640, 380
    left, right, top, bottom = 34, 92, 22, 24
    x0, x1, y0, y1 = 2012.0, 2026.5, 50.0, 280.0

    def sx(x: float) -> float:
        return left + (x - x0) / (x1 - x0) * (W - left - right)

    def sy(y: float) -> float:
        return top + (y1 - y) / (y1 - y0) * (H - top - bottom)

    controls = index[index["source"].isin(CONTROLS)]["index"]
    lo, hi = float(controls.min()), float(controls.max())
    parts = [
        f'<svg class="chart" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img">',
        "<title>AI vocabulary index by half-year, 2012 to 2026</title>",
        # no-ChatGPT noise band, from the two control chambers
        f'<rect x="{sx(x0):.1f}" y="{sy(hi):.1f}" width="{sx(x1) - sx(x0):.1f}" height="{sy(lo) - sy(hi):.1f}" '
        'fill="#e3e8f1" rx="3"/>',
    ]
    for tick in (100, 150, 200, 250):
        cls = "ref" if tick == 100 else "grid"
        parts.append(f'<line x1="{sx(x0):.1f}" x2="{sx(x1):.1f}" y1="{sy(tick):.1f}" y2="{sy(tick):.1f}" class="{cls}"/>')
        parts.append(f'<text x="{left - 6}" y="{sy(tick) + 4:.1f}" class="t-axis" text-anchor="end">{tick}</text>')
    for year in range(2012, 2027, 2):
        parts.append(f'<text x="{sx(year):.1f}" y="{H - 8}" class="t-axis" text-anchor="middle">{year}</text>')
    # ChatGPT release
    cx = sx(CHATGPT)
    parts.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{sy(y1):.1f}" y2="{sy(y0):.1f}" class="release"/>')
    parts.append(f'<text x="{cx - 6:.1f}" y="{sy(y1) - 6:.1f}" class="t-release" text-anchor="end">ChatGPT</text>')
    parts.append(
        f'<image href="../../web/assets/img/chatgpt.webp" x="{cx - 76:.1f}" y="{sy(y1) - 20:.1f}" width="17" height="17"/>'
    )

    ends = []
    for source in ("senat", "assemblee", "us_congress"):
        part = index[index["source"] == source].sort_values("x")
        points = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(part["x"], part["index"]))
        width = 2.6 if source == "us_congress" else 1.8
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{COLORS[source]}" stroke-width="{width}" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        last = part.iloc[-1]
        ends.append((source, sx(last["x"]), sy(last["index"])))
    for source, ex, ey in ends:
        parts.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="3.6" fill="{COLORS[source]}" stroke="#fff" stroke-width="2"/>')
        parts.append(f'<text x="{ex + 7:.1f}" y="{ey + 4:.1f}" class="t-label">{LABELS[source]}</text>')
    # call-out on the US peak
    us = index[index["source"] == "us_congress"].set_index("period")
    px, py = sx(us.loc["2024-H1", "x"]), sy(us.loc["2024-H1", "index"])
    parts.append(f'<text x="{px + 8:.1f}" y="{py + 4:.1f}" class="t-callout">'
                 f'{us.loc["2024-H1", "index"]:.0f} in early 2024</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build() -> Path:
    run = latest_run()
    html = TEMPLATE.read_text(encoding="utf-8")
    values = numbers(run) | {"chart": chart(run), "run": run.name.split("_date")[0]}
    for key, value in values.items():
        html = html.replace("{{" + key + "}}", value)
    missing = [part.split("}}")[0] for part in html.split("{{")[1:]]
    if missing:
        raise KeyError(f"placeholders without a value: {missing}")
    # the page is printed from build/, so relative links must point back to the template folder
    html = html.replace("<head>", f'<head>\n<base href="{TEMPLATE.parent.as_uri()}/">', 1)
    BUILD.mkdir(parents=True, exist_ok=True)
    page = BUILD / "white_book.html"
    page.write_text(html, encoding="utf-8")
    print(f"run      : {run.name}")
    print(f"html     : {page}")
    return page


def print_pdf(page: Path) -> None:
    if not EDGE.exists():
        raise FileNotFoundError(f"Microsoft Edge not found at {EDGE}")
    command = [
        str(EDGE), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--print-to-pdf-no-header",
        "--run-all-compositor-stages-before-draw", "--virtual-time-budget=15000",
        f"--print-to-pdf={PDF}", page.as_uri(),
    ]
    subprocess.run(command, check=True, capture_output=True, timeout=120)
    import fitz  # PyMuPDF, in basic_env

    with fitz.open(PDF) as doc:
        pages = doc.page_count
        fonts = sorted({font[3].split("+")[-1] for p in doc for font in p.get_fonts()})
    print(f"pdf      : {PDF} ({pages} page{'s' if pages > 1 else ''})")
    print(f"fonts    : {', '.join(fonts)}")
    if pages != 1:
        sys.exit("ERROR: the White Book must fit on ONE page (rule: exceeding the limit disqualifies the team)")


if __name__ == "__main__":
    print_pdf(build())
