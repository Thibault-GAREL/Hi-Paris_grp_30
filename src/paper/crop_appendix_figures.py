# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Cut the appendix figures of the team's methodological note into vector PDFs for LaTeX.

The figures only exist inside paper/papier_scientifique_emotions_illustre_corrige.pdf
(pages 3 to 9). Each one is copied as a vector clip of its page (no rasterisation),
without the page header and the caption, which LaTeX writes again. The speech quotes
of figure 1 are blanked first (no competition text and no member name in the paper).

Usage, from the project root (basic_env, PyMuPDF):

    python -m src.paper.crop_appendix_figures
"""

from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF

from src.web.make_task1_figures import SOURCE, blank_quotes

OUT = Path(__file__).resolve().parents[2] / "paper" / "scientific_paper" / "assets"
X0, X1 = 40, 556
# figure name -> (page number, top, bottom) in points, between the page subtitle and the caption
CLIPS = {
    "figA_1a": (3, 100, 392),
    "figA_1b": (3, 432, 737),
    "figA_2a": (4, 100, 700),
    "figA_2b": (5, 100, 700),
    "figA_3a": (6, 100, 414),
    "figA_3b": (6, 448, 764),
    "figA_4a": (7, 100, 411),
    "figA_4b": (7, 443, 759),
    "figA_5a": (8, 100, 392),
    "figA_5b": (8, 425, 737),
    "figA_6": (9, 100, 443),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with fitz.open(SOURCE) as source:
        blank_quotes(source[2])  # page 3, figure 1
        for name, (number, top, bottom) in CLIPS.items():
            clip = fitz.Rect(X0, top, X1, bottom)
            with fitz.open() as out:
                page = out.new_page(width=clip.width, height=clip.height)
                page.show_pdf_page(page.rect, source, number - 1, clip=clip)
                out.save(OUT / f"{name}.pdf", garbage=3, deflate=True)
            print(f"{name}: page {number}, {clip.width:.0f} x {clip.height:.0f} pt")


if __name__ == "__main__":
    main()
