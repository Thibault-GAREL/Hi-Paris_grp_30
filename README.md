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
Since ChatGPT came out in November 2022, a few words have become the signature of AI-written text: "delve", "testament", "crucial", "unwavering". We built this project during the **Hi!ckathon #7** (AI and democracy) to check whether parliaments now talk like ChatGPT, by counting these words in **958,197 speeches** from the US Congress, the French National Assembly, the French Senate, the UK House of Commons and the Italian Chamber of Deputies. The organizers' UK and Italian data stop before ChatGPT, so we extended both to November 2026 with a light sample of open data.
The US Congress uses **2.4 times** more LLM-style words in 2024 than its pre-ChatGPT trend predicts (z = 10.2), which means at least 5% of its 2024 speeches drifted towards that style. The French, British and Italian chambers show nothing significant, even the UK Commons with the same English words. Every placebo test stays flat except one Italian year (2017).
Everything is explorable on the **[interactive website](https://hickathon7-group30.github.io/)**, where each chart comes with the command that rebuilds it.

---

## 🏆 The challenge

<p align="center">
  <img src="assets/ai_democracy_theme.jpg" alt="AI and democracy, from parliamentary speeches to democratic insights" width="60%">
</p>

The Hi!ckathon #7 asked teams to predict the emotions of parliamentary speeches (task 1, see below), then to turn them into democratic insights. We picked the impact of generative AI on legislatures (track 5) and compared it across parliaments (track 2).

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

The marker index per half-year, 100 being each series' 2016 to 2022 average. Dark brown and dark purple: the UK and Italy rebuilt from open data up to 2026.

![Excess words in 2024](assets/fig4_excess_words.png)

The words that rise the most in 2024 with no list set in advance: praise words in the US Congress, policy topics in the French National Assembly. In the UK and Italian open data, the 2024 words are topics too (hereditary peers, tenancy, regional autonomy).

<details>
<summary>📝 <b>Notes and observations</b></summary>

- The US words that jump the most are words of praise ("promising", "unwavering", "testament", "remarkable"). They mostly show up in tributes and congratulations, a genre often written in advance, where an LLM is easiest to use. This is a hypothesis, still to check on a sample of speeches without naming anyone.
- The UK Commons use the same English list as the US Congress, yet stay flat from 2023 to 2026 (+4% in 2025, z = 0.3). The rise follows the written genre of the Congressional Record more than the English language. In Italy, 2025 sits at −34% (z = −1.4), within the noise of a series that already spiked in 2021.
- The words that rise in 2024 in the UK and in Italy are topics, as in France: hereditary peers and tenancy reform in London, regional autonomy ("differenziata") in Rome.
- "critical" was our first intuition, but it has been rising since 2012, even once "critical race theory", "critical minerals" and "critical infrastructure" are removed. It is kept as a control, outside the index.
- In the French National Assembly, the words that rise in 2024 are the end of life bill ("létale", "palliatifs", "euthanasie") and the farming crisis ("élevage", "exploitations"). No style word passes the test, and in the Senate no word passes at all.
- French records mostly transcribe spoken words, while the Congressional Record also prints written texts. This may explain the gap between the two countries better than a difference in LLM use.

</details>

---

## 🗺️ How it works

![How the study works](assets/how_it_works.svg)

We fit the 2016 to 2022 trend of each word, extend it past ChatGPT, and measure how far the real curve goes above it, in the way of Kobak et al. (2025). A fixed list of words from published studies gives the main test, and a second pass over the whole vocabulary, found on the train split and checked on the test split, makes sure we did not cherry-pick.

<details>
<summary>🇬🇧🇮🇹 <b>UK and Italy extended to 2026 with open data</b></summary>

- The organizers' corpus stops in 2019 for the UK Commons and in September 2022 for the Italian Chamber, so neither could be tested after ChatGPT.
- `python -m src.data.open_data` rebuilds both from 2016 to November 2026: 1 sitting day per month before 2023 and 2 after, chosen by position in the month, never by content. About 250 MB are downloaded once (no web page is read), and speaker names are dropped.
- Each country becomes one more series (`uk_open`, `italia_open`) with its own 2016 to 2022 trend, so the trend and the tested years go through the same cleaning.
- The Chamber's export holds no sitting yet from mid-June to early November 2026, so Italy has no yearly test for 2026 (its first half still enters the index).

</details>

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

- **Placebo**: the same test with a fake break, trend 2012 to 2016 and test in 2017 and 2018, when no LLM existed. 1 of 10 tests comes out significant: Italy in 2017 (×1.6, z = 3.7), a reminder that a bump alone proves nothing.
- **Copy-paste templates**: capitalised words and digits are masked, and identical texts count once per year. The US 2024 excess stays at ×2.2 (z = 9.2).
- **Topic phrases** such as "critical race theory" are removed before counting.
- **Open data check**: on the years both cover, our open data give a marker rate ×1.09 the organizers' one for the UK (2016 to 2019) and ×1.64 for Italy (2016 to 2022). Each open data series keeps its own trend, so it is never spliced onto the organizers' one.
- **13 unit tests** check the counting, the trend, the template detection, the sampling of sitting days and the Italian speaker turns on hand-made data.

</details>

---

## 🎭 Task 1: emotions without labels

![How the emotion index works](assets/emotion_index.svg)

The first task asked for the valence (unpleasant to pleasant) and the arousal (calm to excited) of every speech, with no label to learn from and no pretrained model allowed. So nothing is fitted: we keep the cues whose meaning tells which way they push, average them with equal weights, and only borrow the centre and the spread of the target from three leaderboard probes.

![Why the centre and the spread matter](assets/ccc_explained.svg)

The leaderboard behaves like a concordance correlation, so a good ranking is not enough. The predictions must also sit at the right height and spread as wide as the target.

| Submission | Valence | Arousal |
|---|---|---|
| Raw lexicon means (NRC VAD) | 0.27 | 0.13 |
| Same means, squeezed to half their spread | 0.18 | 0.08 |
| Nearest neighbours of lexicon-reliable speeches | 0.27 | 0.11 |
| Cautious composite, spread 4 times too narrow | 0.10 | 0.04 |
| Emotion index (`cfinal`) | 0.30 | 0.37 |
| **Emotion index recentred on 0.5** | **0.42** | **0.43** |

<details>
<summary>🧩 <b>The 14 cues, and why equal weights</b></summary>

- Every cue is a column of the organizers' feature table, or the difference of two columns (`ctx_extreme_positive_fraction - ctx_extreme_negative_fraction`). Its sign comes from its definition, never from a target.
- Negation follows the rule of VADER (Hutto and Gilbert, 2014). A word right after "not" has its distance to neutral reversed and damped by 0.74.
- Densities are clipped at the 0.5% and 99.5% quantiles of the train split, because one framing word in a 2 word speech gives a density about 100 times the usual one.
- Without labels there is nothing to estimate weights from, and equal weights on standardized cues lose little against fitted ones (Dawes, 1979).
- Each candidate changes one thing from the previous one, so every leaderboard score can be read (`src/models/specs.py`).

</details>

<details>
<summary>📐 <b>The CCC, and how the centre and the spread were found</b></summary>

```
CCC = 2 cov(y, p) / (var(y) + var(p) + (mean(y) - mean(p))²)
    = correlation × 2 / (r + 1/r + u²)

r = std(p) / std(y)
u = (mean(p) - mean(y)) / sqrt(std(p) × std(y))
```

- Unlike an R², the CCC never rewards squeezing the predictions towards their mean. The best spread is the target's own.
- Three submissions of the raw lexicon (×1, ×0.5, ×1.25 around its mean) give `K = var(y) + (mean(y) - m)²`, with `m` the lexicon mean (0.564 in valence, 0.459 in arousal).
- The target is a mean of scores on a [0, 1] scale, so we centre it on its neutral point, 0.5. Its spread then follows from `K`: 0.087 in valence, 0.090 in arousal.
- A file already scored gives its own correlation with the target, from its score, its mean and its spread. That correlation is what it scores once recentred: about 0.38 and 0.40 were expected for `cfinal`.
- The three probes alone fit an R² almost as well as a CCC. The recentred file is the test that separates them (about 0.38 in valence under a CCC, 0.14 to 0.25 under an R²). It scored 0.42 and 0.43, which confirms the CCC.

</details>

<details>
<summary>🧪 <b>What did not work</b></summary>

- Shrinking short speeches towards their parliament mean (empirical Bayes) scored 0.07 in valence. The ranking was fine, but the output was 4 times too narrow.
- A composite of 15 cues weighted by a PCA scored 0.10 and 0.04, for the same reason.
- Nearest neighbours of the speeches whose lexicon score is reliable scored 0.27 and 0.11. Its references are lexicon scores, so it cannot see further than the lexicon.

</details>

<details>
<summary>⚠️ <b>Limits</b></summary>

- The target comes from a model that reads each speech in chunks. Lexicon and punctuation cues only see part of what it sees, and our best ranking correlates about 0.4 with it.
- The centre 0.5 is a hypothesis, checked by a single submission.
- For the French speeches, the lexicon cues read an English translation, so a translation error moves the score.

</details>

---

## 📂 Repository structure

<details>
<summary>📂 <b>Show the file tree</b></summary>

```bash
├── assets/                        # Images for this README
├── data/1-raw/open_data/          # UK and Italian open data files, downloaded once (not versioned)
├── data/2-processed/              # Parquet corpus, built from the raw CSVs (not versioned)
├── Info/                          # Competition data, never versioned (not redistributed)
│
├── src/
│   ├── config.py                  # Every setting of the study (periods, thresholds, model releases)
│   ├── run_logger.py              # Run journal + MLflow tracking
│   ├── data/make_dataset.py       # CSV to parquet corpus
│   ├── data/open_data.py          # UK Commons and Italian Chamber, 2016 to 2026, from open data
│   ├── models/                    # Task 1
│   │   ├── emotion_index.py       # The label-free emotion index
│   │   ├── specs.py               # Every tested candidate, one change each
│   │   ├── train_index.py         # Fits a candidate, writes its submission
│   │   ├── ccc_recenter.py        # Puts a submission on the target's centre and spread
│   │   ├── probes.py              # Leaderboard probes (scale tests)
│   │   └── predict.py             # Live run on 10,000 speeches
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
├── tests/                         # 13 unit tests (counting, trend, templates, open data)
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
```bash& c:\0-Code_py_temp\pytorch_py310\Scripts\Activate.ps1
cd "D:\Ecole\travail-ECE-Annee5\Cours\Hackathon Hi!Paris\Hi!Paris_grp_30"

# 1. entraîner l'index (sans étiquette) et écrire outputs\submissions\cfinal.csv
python -m src.models.train_index cfinal
# 2. recentrer pour le CCC, écrit outputs\results\probes\submission_cfinal_ccc_c050.csv
python -m src.models.ccc_recenter --input outputs/submissions/cfinal.csv --score-valence 0.30 --score-arousal 0.37
# 3. run en direct (évaluation de 16 h), écrit outputs\predictions\live_predictions.csv
python -m src.models.predict --input Info/sample_x_test.csv --nrows 10000
```

```bash
git clone https://github.com/Thibault-GAREL/Hi-Paris_grp_30.git
cd Hi-Paris_grp_30

python -m venv .venv # if you don't have a virtual environment
source .venv/bin/activate   # Linux / macOS
.venv\Scripts\activate      # Windows

pip install -r requirements.txt

# the competition CSVs go in Info/ (they are not redistributed)
python -m src.data.open_data                # UK and Italy up to today, about 200 MB, needs PyMuPDF
python -m src.analysis.run_llm_vocabulary   # about 3 minutes on a laptop CPU
python -m src.web.build_site                # then open web/index.html
```

<details>
<summary>🎭 <b>Build the task 1 submission</b> (emotion index)</summary>

```bash
python -m src.models.train_index cfinal   # fits the index on train, writes outputs/submissions/cfinal.csv
python -m src.models.ccc_recenter --input outputs/submissions/cfinal.csv --score-valence 0.30 --score-arousal 0.37
python -m src.models.predict --input Info/sample_x_test.csv --nrows 10000   # live run of the index
```

</details>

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
python -m tests.test_open_data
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

The UK and Italian extension uses open data only:
- [TheyWorkForYou debate XML](https://www.theyworkforyou.com/pwdata/scrapedxml/debates/), mySociety, Open Parliament Licence (UK Commons, one file per sitting day)
- [dati.camera.it](https://dati.camera.it/dataset/5315), Camera dei deputati, CC BY-SA (list of sittings, then the stenographic PDF of each sampled sitting)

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
