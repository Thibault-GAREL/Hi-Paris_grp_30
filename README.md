# 🏛️🤖 Do parliaments talk like ChatGPT?

![Python](https://img.shields.io/badge/python-3.10-blue.svg)
![pandas](https://img.shields.io/badge/pandas-2.3.3-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-orange.svg)
![MLflow](https://img.shields.io/badge/MLflow-3.10-0194E2.svg)
[![Website](https://img.shields.io/badge/website-hickathon7--group30.github.io-FF4B4B.svg)](https://hickathon7-group30.github.io/)

![License](https://img.shields.io/badge/license-LGPL--3.0-green.svg)
![Contributions](https://img.shields.io/badge/contributions-welcome-orange.svg)

<p align="center">
  <img src="assets/hickathon_banner.jpg" alt="Hi! PARIS Hi!ckathon 2026 banner" width="100%">
</p>

---

## 📝 Project Description
Since ChatGPT came out in November 2022, a few words have become the signature of AI-written text: "delve", "testament", "crucial", "unwavering". We built this project during the **Hi!ckathon #7** (AI and democracy) to check whether parliaments now talk like ChatGPT, by counting these words in **573,644 speeches** from the US Congress, the French National Assembly, the French Senate and the UK House of Commons.
The US Congress uses **2.4 times** more LLM-style words in 2024 than its pre-ChatGPT trend predicts (z = 10.2), which means at least 5% of its 2024 speeches drifted towards that style. The French Parliament shows nothing significant, and every placebo test stays flat.
Everything is explorable on the **[interactive website](https://hickathon7-group30.github.io/)**, where each chart comes with the command that rebuilds it.

---

## 🏆 The challenge

<p align="center">
  <img src="assets/ai_democracy_theme.jpg" alt="AI and democracy, from parliamentary speeches to democratic insights" width="60%">
</p>

The Hi!ckathon #7 asked teams to turn parliamentary speeches into democratic insights. We picked the impact of generative AI on legislatures (track 5) and compared it across parliaments (track 2).

---

## Example Outputs

<p align="center">
  <img src="assets/site_home.png" alt="Home page of the website" width="80%">
</p>

The [website](https://hickathon7-group30.github.io/), in English and French, with a light and a dark theme.

<p align="center">
  <img src="assets/site_global_trend.png" alt="Every marker word ticked, the global trend" width="80%">
</p>

Tick every marker word and the global trend appears: flat until 2022 in the US Congress, then almost twice as high in 2024.

![LLM vocabulary index](assets/fig1_marker_index.png)

The marker index per half-year, 100 being each parliament's 2016 to 2022 average.

![Excess words in 2024](assets/fig4_excess_words.png)

The words that rise the most in 2024 with no list set in advance: praise words in the US Congress, policy topics in the French National Assembly.

<details>
<summary>📝 <b>Notes and observations</b></summary>

- The US words that jump the most are words of praise ("promising", "unwavering", "testament", "remarkable"). They mostly show up in tributes and congratulations, a genre often written in advance, where an LLM is easiest to use. This is a hypothesis, still to check on a sample of speeches without naming anyone.
- "critical" was our first intuition, but it has been rising since 2012, even once "critical race theory", "critical minerals" and "critical infrastructure" are removed. It is kept as a control, outside the index.
- In the French National Assembly, the words that rise in 2024 are the end of life bill ("létale", "palliatifs", "euthanasie") and the farming crisis ("élevage", "exploitations"). No style word passes the test, and in the Senate no word passes at all.
- French records mostly transcribe spoken words, while the Congressional Record also prints written texts. This may explain the gap between the two countries better than a difference in LLM use.

</details>

---

## 🗺️ How it works

![How the study works](assets/how_it_works.svg)

We fit the 2016 to 2022 trend of each word, extend it past ChatGPT, and measure how far the real curve goes above it, in the way of Kobak et al. (2025). A fixed list of words from published studies gives the main test, and a second pass over the whole vocabulary, found on the train split and checked on the test split, makes sure we did not cherry-pick.

<details>
<summary>📐 <b>The marker lists</b></summary>

- **English (28 words)**: delve, showcase, underscore, intricate, meticulous, commendable, pivotal, crucial, notably, comprehensive, realm, tapestry, testament, navigate, landscape, seamless, multifaceted, nuanced, unwavering, vibrant, paramount, bolster, embark, resonate, transformative, holistic, adept, robust.
- **French (18 words)**: our translation of the same style words (crucial, primordial, incontournable, indéfectible, indéniable, minutieux, méticuleux, « témoigne de », naviguer, paysage, robuste, holistique, transformateur, nuancé, pilier, levier, mosaïque, approfondi). No published French list exists, so this one is a hypothesis.
- Every word is a regular expression, so all its forms count ("delve", "delves", "delved", "delving"). The lists live in `src/analysis/llm_markers.py`.

</details>

<details>
<summary>📐 <b>The statistical test</b></summary>

- Rate of marker words per million words, per parliament and per year (per half-year for the index).
- Counterfactual: least-squares line on 2016 to 2022, extended to the tested year. The variant of Kobak et al. (last increase only) is kept as a robustness column.
- z-score: gap divided by its uncertainty, which adds the counting noise of the year and the year to year noise of the trend. Above 2, the gap is unlikely to be chance.
- Share of speeches with at least one marker word: its excess over the trend is a lower bound on the share of speeches touched by LLM wording.
- Discovery: every lower-case word of 3 letters or more (capitalised names are left out by design), ratio ≥ 1.5, z ≥ 4, at least 30 speeches, then replicated on the test split.

</details>

<details>
<summary>🧪 <b>The robustness checks</b></summary>

- **Placebo**: the same test with a fake break, trend 2012 to 2016 and test in 2017 and 2018, when no LLM existed. 0 of 8 tests come out significant.
- **Copy-paste templates**: capitalised words and digits are masked, and identical texts count once per year. The US 2024 excess stays at ×2.2 (z = 9.2).
- **Topic phrases** such as "critical race theory" are removed before counting.
- **8 unit tests** check the counting, the trend and the template detection on hand-made data.

</details>

---

## 📂 Repository structure

<details>
<summary>📂 <b>Show the file tree</b></summary>

```bash
├── assets/                        # Images for this README
├── data/2-processed/              # Parquet corpus, built from the raw CSVs (not versioned)
├── Info/                          # Competition data, never versioned (not redistributed)
│
├── src/
│   ├── config.py                  # Every setting of the study (periods, thresholds, model releases)
│   ├── run_logger.py              # Run journal + MLflow tracking
│   ├── data/make_dataset.py       # CSV to parquet corpus
│   ├── analysis/
│   │   ├── llm_markers.py         # A priori marker lists, controls and topic phrases
│   │   ├── llm_vocabulary.py      # Counting, trend, excess, discovery, templates
│   │   ├── plots.py               # Static figures (PNG and PDF)
│   │   └── run_llm_vocabulary.py  # Runs the whole study
│   └── web/
│       ├── build_site.py          # Copies the latest results into web/data/
│       └── show.py                # Prints the numbers behind one chart
│
├── web/                           # The website (static, published on GitHub Pages)
├── tests/test_llm_vocabulary.py   # 8 unit tests
├── outputs/                       # Results, logs and figures of every run
├── mlruns/                        # MLflow store
│
├── requirements.txt
├── LICENSE
└── README.md
```

</details>

---

## 💻 Run it on Your PC
Clone the repository and install dependencies:
```bash
git clone https://github.com/Thibault-GAREL/Hi-Paris_grp_30.git
cd Hi-Paris_grp_30

python -m venv .venv # if you don't have a virtual environment
source .venv/bin/activate   # Linux / macOS
.venv\Scripts\activate      # Windows

pip install -r requirements.txt

# the competition CSVs go in Info/ (they are not redistributed)
python -m src.analysis.run_llm_vocabulary   # about 3 minutes on a laptop CPU
python -m src.web.build_site                # then open web/index.html
```

<details>
<summary>🔍 <b>Print the numbers behind one chart</b></summary>

```bash
python -m src.web.show                         # list the charts
python -m src.web.show index-us                # marker index of the US Congress
python -m src.web.show words-us --word crucial # one word, per year
python -m src.web.show tests                   # every statistical test
```

</details>

<details>
<summary>🧪 <b>Run the unit tests and open MLflow</b></summary>

```bash
python -m tests.test_llm_vocabulary   # no pytest needed
mlflow ui                             # every run, its parameters and metrics
```

</details>

<details>
<summary>🌐 <b>Publish the website on GitHub Pages</b></summary>

The site lives in `web/` and is published alone to the `hickathon7-group30.github.io` repository of the team organization:

```bash
python -m src.web.deploy --dry-run   # see what would change
python -m src.web.deploy             # copy web/, commit and push the site repository
```

</details>

---

## 📖 Inspiration / Sources
This project was made during the **Hi!ckathon #7** (27 to 30 November 2026) organized by [Hi! PARIS](https://github.com/hi-paris), the AI center of HEC Paris and Institut Polytechnique de Paris. The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.

The method builds on:
- [Delving into ChatGPT usage in academic writing through excess vocabulary](https://arxiv.org/abs/2406.07016), Kobak et al. (paper)
- [Monitoring AI-modified content at scale](https://arxiv.org/abs/2403.07183), Liang et al. (paper)
- [Empirical evidence of large language model's influence on human spoken communication](https://arxiv.org/abs/2409.01754), Yakura et al. (paper)
- [Why does ChatGPT "delve" so much?](https://aclanthology.org/2025.coling-main.426), Juzek and Ward (paper)
- [La fièvre parlementaire](https://cepremap.fr/depot/2025/01/2025-01-Fievre-Parlementaire.pdf), Algan, Subtil and Renault (report)

---

## 👥 The team

<table align="center">
  <tr>
    <td align="center" width="20%"><img src="assets/team/daniel-bal.png" alt="Daniel Bal" width="120"><br><b>Daniel Bal</b></td>
    <td align="center" width="20%"><img src="assets/team/noah-belz.png" alt="Noah Belz" width="120"><br><b>Noah Belz</b></td>
    <td align="center" width="20%"><img src="assets/team/rayane-djoma.png" alt="Rayane Djoma" width="120"><br><b>Rayane Djoma</b></td>
    <td align="center" width="20%"><img src="assets/team/thibault-garel.png" alt="Thibault Garel" width="120"><br><b>Thibault Garel</b></td>
    <td align="center" width="20%"><img src="assets/team/joao-pedro.png" alt="Joao Pedro Pereira de Almeida Tavares de Lima" width="120"><br><b>Joao Pedro Pereira de Almeida Tavares de Lima</b></td>
  </tr>
</table>

Group 30 of the Hi!ckathon #7, 27 to 30 November 2026 at ENSTA.

Code created by me 😎, Thibault GAREL - [Github](https://github.com/Thibault-GAREL)
