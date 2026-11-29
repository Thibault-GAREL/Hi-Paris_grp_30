# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Turn the diagnostic figures of the first task 1 approach into images for the website appendix.

The figures (Gaussian confidence, Pearson matrices, feature clustering, PCA, weighted
KNN, choice of K) only exist as pages 3 to 9 of the team's methodological note. The
2-page paper cannot hold them (exceeding the limit disqualifies the team), so they go
to the website appendix instead, which has no page limit.

Figure 1 quotes four speeches of the competition data, one of them naming a member.
Those quotes are blanked before rendering: the data are not redistributed and no
member is named on the site.

Usage, from the project root (basic_env, PyMuPDF and Pillow):

    python -m src.web.make_task1_figures
"""

from __future__ import annotations

import io
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "paper" / "papier_scientifique_emotions_illustre_corrige.pdf"
OUT = ROOT / "web" / "assets" / "img" / "task1"
# page number (1-based) -> image name
PAGES = {
    3: "fig1_gaussian_confidence",
    4: "fig2a_pearson_valence",
    5: "fig2b_pearson_arousal",
    6: "fig3_feature_clustering",
    7: "fig4_pca_projection",
    8: "fig5_weighted_knn",
    9: "fig6_choice_of_k",
}
QUOTE_MARK = "“"
DPI = 150


def blank_quotes(page: fitz.Page) -> int:
    """Redact every line of a speech quote (it starts with “ and ends with …”)."""
    lines = [
        (fitz.Rect(line["bbox"]), "".join(span["text"] for span in line["spans"]))
        for block in page.get_text("dict")["blocks"] if block.get("type") == 0
        for line in block["lines"]
    ]
    count, inside = 0, False
    for rect, text in lines:
        if text.lstrip().startswith(QUOTE_MARK):
            inside = True
        if inside:
            page.add_redact_annot(rect + (-1, -1, 1, 1), text="", fill=(1, 1, 1))
            count += 1
            if text.rstrip().endswith("”"):
                inside = False
    page.apply_redactions()
    return count


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with fitz.open(SOURCE) as doc:
        for number, name in PAGES.items():
            page = doc[number - 1]
            removed = blank_quotes(page)
            pixmap = page.get_pixmap(dpi=DPI)
            image = Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("RGB")
            path = OUT / f"{name}.webp"
            image.save(path, "WEBP", quality=86)
            note = f", {removed} quote lines blanked" if removed else ""
            print(f"page {number} -> {path.relative_to(ROOT)} ({path.stat().st_size // 1024} Ko{note})")


if __name__ == "__main__":
    main()
