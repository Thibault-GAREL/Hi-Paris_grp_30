# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Rewrite section 7 of the team's methodological note, and add figure 7 to its appendix.

The note (paper/papier_scientifique_emotions_illustre_corrige.pdf) has no source file,
so section 7 is replaced in place: its block on page 2 is blanked and the new text is
written in the same box, with Cambria and Calibri (metric twins of the Caladea and
Carlito fonts of the note). Every other section and appendix page stays untouched.

Usage, from the project root (basic_env, PyMuPDF):

    python -m src.paper.rewrite_section7

Outputs, in paper/:
    papier_scientifique_emotions_v2.pdf          the full note, appendix included
    papier_scientifique_emotions_v2_2pages.pdf   pages 1 and 2 only (the 2-page limit)
"""

from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "paper" / "papier_scientifique_emotions_illustre_corrige.pdf"
FIGURE = ROOT / "paper" / "scientific_paper" / "assets" / "fig_emotion.png"
OUT_FULL = ROOT / "paper" / "papier_scientifique_emotions_v2.pdf"
OUT_SHORT = ROOT / "paper" / "papier_scientifique_emotions_v2_2pages.pdf"
FONTS = fitz.Archive("C:/Windows/Fonts")

# Section 7 block on page 2: from its heading (y = 180) to the heading of section 8 (y = 431.6).
SECTION_7 = fitz.Rect(50, 177, 548, 429.5)

CSS = """
@font-face { font-family: Cambria; src: url(cambria.ttc); }
@font-face { font-family: Cambria; font-weight: bold; src: url(cambriab.ttf); }
@font-face { font-family: Cambria; font-style: italic; src: url(cambriai.ttf); }
@font-face { font-family: Calibri; font-weight: bold; src: url(calibrib.ttf); }
@font-face { font-family: Calibri; src: url(calibri.ttf); }
* { margin: 0; padding: 0; }
body { font-family: Cambria; font-size: 10.5pt; color: #20262d; line-height: 1.2; }
h2 { font-family: Calibri; font-weight: bold; font-size: 12pt; color: #203d58; margin-top: 0; margin-bottom: 3pt; }
p { margin-top: 0; margin-bottom: 3pt; text-align: left; }
p.eq { text-align: center; margin-top: 0; margin-bottom: 2pt; }
"""

SECTION_7_HTML = """
<h2>7. Task 1 : transformation du dataset et indice émotionnel</h2>
<p>En parallèle de l’approche gaussienne et KNN, l’indice <b>cfinal</b> n’apprend aucun coefficient sur des labels.</p>
<p><b>Sélection et orientation.</b> Quatorze indicateurs, chacun une colonne des organisateurs ou une différence de deux colonnes,
sont retenus pour leur sens. <i>Valence (4)</i> : moyenne NRC corrigée de la négation, mots extrêmes positifs moins négatifs,
part des mots au-dessus de 0,6 moins sous 0,4, cadrage positif moins négatif. <i>Arousal (10)</i> : moyenne NRC, mots activants,
mots négatifs et activants, exclamations, confrontation, intensifieurs, écart de la valence au neutre, magnitude émotionnelle,
adresse directe et questions. Le signe s<sub>j</sub> ∈ {−1, +1} est fixé a priori, jamais par une cible.</p>
<p><b>Négation et écrêtage.</b> Comme dans VADER (Hutto et Gilbert, 2014), un mot nié devient x′ = 0,5 − 0,74(x − 0,5),
soit la correction de la section 6 avec λ = 0,87. Les densités sont écrêtées (quantiles 0,5 % et 99,5 %).</p>
<p><b>Agrégation.</b> Chaque indicateur est centré-réduit sur le train, puis moyenné à poids égaux :</p>
<p class="eq">I = (1/q) Σ<sub>j</sub> s<sub>j</sub>(F<sub>j</sub> − μ<sub>j</sub>)/σ<sub>j</sub>.</p>
<p>Des poids égaux évitent d’estimer des poids sans labels (Dawes, 1979). I est ramené à l’échelle du lexique,
dispersion ×1,3 en valence et ×1,6 en arousal, car une sortie trop étroite est pénalisée (section 8).</p>
<p><b>Effet de chaque étape.</b> Agréger les familles porte l’arousal de 0,13 à 0,27,
l’expressivité à 0,32, l’élargissement à 0,37 (valence 0,27 à 0,30). Sur le test, les chambres anglophones sont plus
positives (0,58 contre 0,55) et l’arousal de l’Assemblée culmine en 2023 (fig. 7).</p>
"""

APPENDIX_HTML = """
<p class="hd">HI! PARIS HACKATHON &nbsp;•&nbsp; NOTE MÉTHODOLOGIQUE &nbsp;•&nbsp; GROUPE 30</p>
<h1>Émotion prédite par chambre et par année</h1>
<p class="sub">Annexe G &nbsp;•&nbsp; Section 7, indice cfinal sur le test</p>
"""
APPENDIX_CSS = CSS + """
p.hd { font-family: Calibri; font-size: 7.5pt; color: #6b7280; text-align: right; margin-bottom: 14pt; }
h1 { font-family: Calibri; font-weight: bold; font-size: 22pt; color: #20262d; border-bottom: 0.8pt solid #9db3cc;
     padding-bottom: 6pt; margin-bottom: 6pt; }
p.sub { font-family: Calibri; font-size: 11pt; color: #4b5563; }
p.cap { font-size: 10.5pt; }
p.ft { font-family: Cambria; font-size: 8.5pt; color: #6b7280; text-align: right; }
"""
CAPTION_HTML = """
<p class="cap"><b style="color:#203d58">Figure 7.</b> Moyennes annuelles de la valence et de l’arousal prédits par l’indice cfinal,
par chambre, sur les 372 809 discours du test (années d’au moins 300 discours).<br>
Échelle du lexique, avant le recentrage de la section 8. Les scores français reposent sur une traduction anglaise.</p>
"""


def rewrite_section_7(page: fitz.Page) -> None:
    page.add_redact_annot(SECTION_7, fill=(1, 1, 1))
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)
    spare, scale = page.insert_htmlbox(SECTION_7, SECTION_7_HTML, css=CSS, archive=FONTS, scale_low=0.98)  # at most 2 % smaller, invisible
    if spare < 0:
        raise ValueError("the new section 7 does not fit in its box, shorten the text")
    print(f"section 7: written at scale {scale:.2f}, {spare:.0f} pt left in the box")


def add_figure_page(doc: fitz.Document) -> None:
    page = doc.new_page(width=doc[0].rect.width, height=doc[0].rect.height)
    width = page.rect.width
    page.insert_htmlbox(fitz.Rect(54, 30, width - 54, 160), APPENDIX_HTML, css=APPENDIX_CSS, archive=FONTS)
    page.insert_image(fitz.Rect(54, 175, width - 54, 175 + (width - 108) * 370 / 1420), filename=str(FIGURE))
    page.insert_htmlbox(fitz.Rect(54, 330, width - 54, 420), CAPTION_HTML, css=APPENDIX_CSS, archive=FONTS)
    page.insert_htmlbox(fitz.Rect(54, 800, width - 54, 820),
                        f'<p class="ft">Estimation émotionnelle des discours &nbsp;|&nbsp; {doc.page_count}</p>',
                        css=APPENDIX_CSS, archive=FONTS)


def main() -> None:
    with fitz.open(SOURCE) as doc:
        rewrite_section_7(doc[1])
        add_figure_page(doc)
        doc.save(OUT_FULL, garbage=3, deflate=True)
        print(f"full     : {OUT_FULL.relative_to(ROOT)} ({doc.page_count} pages)")
    with fitz.open(OUT_FULL) as doc:
        doc.select([0, 1])
        doc.save(OUT_SHORT, garbage=3, deflate=True)
        print(f"2 pages  : {OUT_SHORT.relative_to(ROOT)} ({doc.page_count} pages)")


if __name__ == "__main__":
    main()
