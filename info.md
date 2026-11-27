# Hi!ckathon #7 · Group 30 · AI & Democracy

Team: Daniel Bal, Noah Belz, Rayane Djoma, Thibault Garel, Joao Pedro Pereira de Almeida Tavares de Lima. Room 13.15.

Sources of this file: `Info/Reglement_Hickathon2026.pdf`, `Info/Opening_Hi!ckathon7.pdf` (slides 34 to 41 and 58 to 74), `Info/Features_dictionary_EN_FR.xlsx`.

## First advice: what is valence, arousal and lexicon?

- **Valence**: how positive or negative a text feels (pleasant vs unpleasant). On the NRC scale, 0 is very negative and 1 is very positive.
- **Arousal**: how intense or activating it is (calm vs agitated). Anger is low valence plus high arousal. Hope is high valence plus high arousal.
- **Dominance**: the third NRC axis (in control vs submissive). It exists only as features (`nrc_D_*`), it is not a target.
- **Lexicon**: a dictionary that gives a score to each word. Here it is the **NRC VAD lexicon** (about 20k English words, each rated by humans on V, A and D between 0 and 1). The `nrc_*` and `ctx_*` features are built by looking up every word of the English version of the speech. It is cheap and explainable, but blind to context (negation, irony, sarcasm). That is why the `ctx_negation_scope_*` and `ctx_intensifier_scope_*` features exist.
- **Targets**: `valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean`. The speech is cut into chunks, each chunk gets a score, and the target is the weighted mean of those scores. How the chunks were scored (human, lexicon or model) and what the weights are is not documented yet (see "Still missing").

## Key dates

| When | What |
|---|---|
| Sun 29 Nov, **4 PM** | All deliverables submitted on HFactory. Leaderboard frozen (best score prize). The rules say 6 PM, the slides say 4 PM: we aim for 4 PM. |
| Sun 29 Nov, 4 to 5 PM | **Live code assessment**: we run preprocessing plus inference on 10,000 rows in front of the coaches. Not showing up or failing to run = disqualified. |
| Sun 29 Nov, evening | The 12 finalist teams are announced. |
| Mon 30 Nov, 6:30 PM | Closing ceremony. 3 minute live pitch for finalists. Awards at 8 PM. |

## The 3 deliverables (due Sunday 29 Nov, 4 PM, on HFactory)

### 1. Data science model and predictions

**What we submit**

- The code, in `.py` or `.ipynb`, Python only, in the **Submissions** section.
- Predictions for `x_test_final.csv` (372,812 rows), in the exact format of `y_test_zero.csv`: `id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean`, in the **Leaderboard** section.
- **10 leaderboard submissions max** for the whole weekend. Every submission must be planned.

**How it is judged**

- Leaderboard score, which gives the "Best score" prize.
- Code quality: it must run live on 10,000 rows (`sample_x_test.csv` is exactly that, 10,000 rows taken from the train set). Clear structure with functions or classes, docstrings, comments, markdown cells.

**Constraints**

- **No pretrained model.** No BERT, CamemBERT, sentence-transformers or LLM embeddings. Everything we train starts from scratch. The `glove_mean_*` columns are features given by the organizers, we can use them.
- **No AutoML**: AutoGluon, H2O AutoML, auto-sklearn, FLAML, TPOT are forbidden.
- Open source licence (LGPL v3 preferred) and this sentence at the top of every code file:

```text
The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
```

**First leads**

- Baseline: gradient boosting (XGBoost) on the 214 given features plus parliament and year, one model per target, 5-fold CV stratified by parliament.
- Rebuild the missing TF-IDF families (word and character n-grams) from `clean_text`, train a Ridge on them, then stack with the boosting.
- Train and test share the same sittings (same date and parliament). Aggregates per sitting, computed out-of-fold, can bring context to very short speeches.
- SHAP values on the boosting give explainability almost for free (track 3, scientific excellence prize).

### 2. Scientific paper (2 pages) and White Book (1 page)

Two separate PDFs. **Going over the page limit = disqualification.** Visualizations are welcome.

**Scientific paper, 2 pages, sections I, III and IV**

- **I. Overview**: problem statement (what is the issue, why it is critical), our project and solution, our team.
- **III. Scientific approach**: technical foundation (preprocessing, model). How we made it frugal, robust and fair.
- **IV. Results and future potential**
  - Answer the challenge with concrete conclusions (evolution of emotionality, differences between parliaments, drivers, interruptions, events).
  - Quantitative evidence, meaningful comparisons, and **at least one visualization** that answers the research question.
  - Interpretation: what explains the patterns, and do they hold once context and method are controlled for?
  - Limits of our conclusions, and which extra analysis or data would help.

**White Book, 1 page, section II (societal impact and use case)**

- Problem and challenge: which issue we address and why it matters.
- Key findings: patterns, differences or relationships, backed by measurable evidence.
- Societal value: what it teaches us about parliamentary discourse, political emotionality or democracy.
- Real-world use case: who could use it (researchers, media, institutions, citizens), for what, and how.
- Key takeaway: the single most important evidence-based conclusion or recommendation.

The rules also ask this file to cover the methodology, its **limits (especially biases)**, the team organisation and the valorisation approach.

### 3. Web platform

- A simple presentation page is enough (a github.io page, a web app, a Figma clickable mockup, or an `.html` file).
- Goal: make our key findings **easy to explore for a broad audience** (the organizers' example: an interactive map of themes by year).
- The link goes in the same HFactory submission form. It must stay online at least until the jury has finished (Mon 30 Nov, evening).
- It is the main input for the Innovation prize, and we can show it during the pitch.

### After the deadline, finalists only: the pitch

- 3 minutes max, live, on Monday 30 Nov at 6:30 PM.
- The rules also describe a recorded video (2:30 to 3:00, one take with no editing, speakers visible on screen). The slides do not list it in Sunday's deadlines. To confirm with the organizers.

## Rules that disqualify the whole team

- **AI tools**: code assistants, LLMs and APIs are allowed **only in their free version**. Any paid tool, subscription, personal credits or **personal GPU** is forbidden during the contest. Only the organizers' tools (HFactory compute) are exempt.
- **No scraping**, no pretrained model, no AutoML.
- **Dataset**: used only for the contest, never shared, deleted at the end. No re-identification, no crossing with other personal data, and never try to rebuild the test labels from public sources.
- **Never attribute intentions, opinions or behaviours to a named person** from model results. On the platform and in the White Book we aggregate by parliament, theme and year. We never rank individual MPs.
- Plagiarism (all parties involved) and a dirty room at the end are also penalized.

## Challenge tracks (free choice, nothing to declare)

1. **Where is emotionality rising?** On which topics does it grow beyond what the topic alone explains? (10 themes and the Vox Populi dataset)
2. **Comparing parliaments**: notable differences in emotionality, with contextual and lexical factors.
3. **Robust and explainable emotionality**: what really drives the evolution of public speech?
4. **Emotion and theatricality**: do the most charged speeches trigger more interruptions and exclamations?
5. **Legislatures and generative AI**: has generative AI had an impact, and how do we detect an AI-written speech?

**Six prizes** (one max per team): best pitch, scientific excellence, best score, innovation, public's prize, **international prize** (best comparisons between parliaments).

## What we have

| File | Rows | Content |
|---|---|---|
| `x_train_final.csv` | 869,896 | ids 0 to 869,895, 217,474 speeches per parliament |
| `x_test_final.csv` | 372,812 | ids 869,896 to 1,242,707, 93,203 per parliament |
| `y_test_zero.csv` | 372,812 | submission template (all zeros) |
| `sample_x_test.csv` / `.xlsx` | 10,000 | rows taken from the train set, for the code assessment |
| `x_Italia.csv` | 438,394 | Italian parliament 2006 to 2022, no id, no source, no target |
| `Features_dictionary_EN_FR.xlsx` | 342 | definition of every feature |
| `dictionnaire_thematiques_parlement.xlsx` | 10 themes | about 50 terms per theme, in FR, EN and IT |

- **Parliaments**: `assemblee` (2007 to 2024), `senat` (1996 to 2026), `uk_commons` (1988 to 2019), `us_congress` (1994 to 2024).
- **Random split**: train and test cover the same dates and the same sittings, balanced by parliament.
- **Very short speeches**: median of 12 words at the Senate, 15 at the Assemblée, 34 in Congress, 68 in the Commons.
- **214 features present**: A surface (29), B NRC lexicon (32), D GloVe (50), F native-language markers (37), G English markers (38), H lexicon in context (28).
- **E (word TF-IDF SVD) and I (char TF-IDF SVD)** are in the dictionary but not in the CSVs. We can rebuild them from `clean_text`.
- B, D, G and H were computed on an English translation that we do not have. We only get `clean_text` in the original language.

## Still missing (ask on Discord or to a blue shirt)

- [ ] **`y_train`**, the targets of the 869,896 train speeches. Not on the Google Drive nor in our files. **Blocking for deliverable 1.**
- [ ] The **leaderboard metric**, and whether it scores valence only or valence and arousal (the slides say valence, the template has both).
- [ ] How the targets were computed: who or what scored the chunks, chunk size, weights.
- [ ] The **Vox Populi dataset** (track 1) and the **German** data announced on slide 34.
- [ ] The HFactory resources: student guide, HFactory guide, notebook to load the data.
- [ ] Is the video required, or only the live pitch for finalists?
