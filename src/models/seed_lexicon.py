# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Seed-word lexicon induced from OUR corpus: no pre-trained model, no leaderboard score.

Method of Rheault et al. (2016, PLoS ONE, "Measuring emotion in parliamentary debates"),
built from scratch on the competition's train speeches:

1. Word vectors per language (French: Assemblée, Sénat; English: UK Commons, US Congress):
   co-occurrences within +-5 words, PPMI with context smoothing 0.75, truncated SVD
   (Levy & Goldberg 2014 show this is what word2vec factorizes).
2. Word score = mean cosine with the "high" seed words minus mean cosine with the "low" ones
   (valence: positive vs negative; arousal: agitated vs procedural). The lexicon keeps the
   2,000 highest and 2,000 lowest words. The seeds are short lists written by hand below.
3. Speech score = sum of its lexicon word scores / number of words. Words after a negation,
   up to the next punctuation mark, count 0 (Rheault, Eq. 3).
4. Calibration: z-score within each language (statistics stored, so a live batch gets the
   same scale), mapped to cfinal's mean per parliament and overall spread. Nothing here
   uses a leaderboard score except that output spread (cfinal's), which cannot change ranks.

Two candidates: seed_lexicon (pure) and seed_cfinal (equal-weight z-average with cfinal).

Usage:
    python -m src.models.seed_lexicon            # trains the lexicons (~10 min), writes both
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from src.config import PROJECT_ROOT, config
from src.models.emotion_index import SUBMISSION_COLUMNS, EmotionIndexModel
from src.models.predict import latest_model_path
from src.models.train_index import FLOAT_FORMAT, SUBMISSIONS_DIR, TEMPLATE_FILE, check_submission
from src.run_logger import RunLogger

LANGUAGE = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}
TARGETS = ("valence", "arousal")
WORD = re.compile(r"[a-zàâäéèêëîïôöùûüçœæ]+")
CLAUSE = re.compile(r"[.,;:!?()«»\"]+")
NEGATIONS = {"en": {"not", "no", "never", "neither", "nor"},
             "fr": {"ne", "n", "pas", "jamais", "aucun", "aucune", "ni", "non", "rien"}}
SEEDS = {
    "en": {
        "valence": (
            "good great excellent welcome thank success successful support benefit progress proud pleased hope "
            "improve achievement happy congratulate praise opportunity freedom peace safe prosperity effective fair "
            "honour grateful celebrate wonderful positive".split(),
            "bad terrible failure fail crisis scandal shame disgrace attack war violence fear worse poor corruption "
            "threat suffer victims death injustice unfair damage problem disaster cruel abuse poverty wrong angry "
            "outrage".split(),
        ),
        "arousal": (
            "outrage outrageous scandal urgent crisis shocking attack fight angry furious disgrace violence "
            "emergency catastrophe alarming terror war appalling demand shameful".split(),
            "amendment clause section report committee procedure paragraph schedule provision regulation "
            "technical routine note review consideration meeting statement information data drafting".split(),
        ),
    },
    "fr": {
        "valence": (
            "bon excellent bienvenue merci remercie succès réussite soutien progrès fier heureux espoir améliorer "
            "félicite chance liberté paix sécurité prospérité efficace juste honneur salue solidarité réjouis utile "
            "avantage confiance belle favorable".split(),
            "mauvais terrible échec crise scandale honte attaque guerre violence peur pire pauvreté corruption menace "
            "souffrance victimes mort injustice injuste dégâts problème catastrophe cruel abus inacceptable colère "
            "indigne grave danger mépris".split(),
        ),
        "arousal": (
            "scandale scandaleux urgence crise choquant attaque combat colère honte violence catastrophe alarmant "
            "terrorisme guerre inacceptable indigne massacre dramatique révolte exige".split(),
            "amendement article alinéa rapport commission procédure paragraphe disposition règlement technique "
            "examen avis réunion rédactionnel coordination information données codification décret modalités".split(),
        ),
    },
}
VOCAB_SIZE, MIN_COUNT, WINDOW, DIM, LEXICON_SIDE = 25_000, 20, 5, 200, 2_000
SPEECHES_PER_LANGUAGE, CHUNK, SEED = 150_000, 20_000, 0


def tokens(text: str) -> list[str]:
    return WORD.findall(str(text).lower().replace("n't", " not "))


def sample_corpus(path: Path, run) -> dict[str, list[str]]:
    """Random sample of train speeches per language (unlabeled text only)."""
    rng = np.random.default_rng(SEED)
    corpus: dict[str, list[str]] = {"fr": [], "en": []}
    total = sum(1 for _ in pd.read_csv(path, usecols=["source"], chunksize=200_000)) * 200_000
    keep = min(1.0, 2.2 * SPEECHES_PER_LANGUAGE * 2 / max(total, 1))
    for chunk in pd.read_csv(path, usecols=["clean_text", "source"], chunksize=CHUNK):
        chunk = chunk[rng.random(len(chunk)) < keep]
        for lang, part in chunk.groupby(chunk["source"].map(LANGUAGE)):
            corpus[lang].extend(part["clean_text"].fillna("").tolist())
    for lang in corpus:
        if len(corpus[lang]) > SPEECHES_PER_LANGUAGE:
            idx = rng.choice(len(corpus[lang]), SPEECHES_PER_LANGUAGE, replace=False)
            corpus[lang] = [corpus[lang][i] for i in np.sort(idx)]
        run.log(f"corpus   : {lang} {len(corpus[lang]):,} speeches")
    return corpus


def word_vectors(texts: list[str], run, lang: str) -> tuple[list[str], np.ndarray]:
    """PPMI co-occurrence matrix of the corpus, factorized by truncated SVD (unit rows)."""
    docs = [tokens(t) for t in texts]
    counts = Counter(w for d in docs for w in d)
    vocab = [w for w, c in counts.most_common(VOCAB_SIZE) if c >= MIN_COUNT]
    index = {w: i for i, w in enumerate(vocab)}
    run.log(f"vocab    : {lang} {len(vocab):,} words, {sum(counts.values()):,} tokens")
    n = len(vocab)
    cooc = sparse.csr_matrix((n, n), dtype=np.float64)
    rows, cols, size = [], [], 0

    def flush() -> None:
        nonlocal cooc, rows, cols, size
        if size:
            r, c = np.concatenate(rows), np.concatenate(cols)
            m = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
            cooc = cooc + m + m.T
            rows, cols, size = [], [], 0

    for d in docs:
        ids = np.array([index.get(w, -1) for w in d], dtype=np.int64)
        for k in range(1, WINDOW + 1):
            if len(ids) <= k:
                break
            a, b = ids[:-k], ids[k:]
            ok = (a >= 0) & (b >= 0)
            rows.append(a[ok]); cols.append(b[ok]); size += int(ok.sum())
        if size > 5_000_000:
            flush()
    flush()
    total = cooc.sum()
    row = np.asarray(cooc.sum(axis=1)).ravel()
    ctx = row ** 0.75
    ctx /= ctx.sum()
    m = cooc.tocoo()
    pmi = np.log((m.data / total) / ((row[m.row] / total) * ctx[m.col]))
    keep = pmi > 0
    ppmi = sparse.csr_matrix((pmi[keep], (m.row[keep], m.col[keep])), shape=(n, n))
    svd = TruncatedSVD(n_components=DIM, random_state=SEED)
    u = svd.fit_transform(ppmi)  # U * S
    w = u / np.sqrt(np.maximum(svd.singular_values_, 1e-9))  # U * S^0.5 (Levy & Goldberg)
    w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)
    return vocab, w


def induce_lexicon(vocab: list[str], w: np.ndarray, lang: str, target: str, run) -> dict[str, float]:
    index = {x: i for i, x in enumerate(vocab)}
    high, low = ([index[s] for s in side if s in index] for side in SEEDS[lang][target])
    scores = (w @ w[high].T).mean(axis=1) - (w @ w[low].T).mean(axis=1)
    order = np.argsort(scores)
    keep = np.concatenate([order[:LEXICON_SIDE], order[-LEXICON_SIDE:]])
    run.log(f"lexicon  : {lang} {target}: {len(high)}+{len(low)} seeds found; top "
            f"{[vocab[i] for i in order[-8:][::-1]]} | bottom {[vocab[i] for i in order[:8]]}")
    return {vocab[i]: float(scores[i]) for i in keep}


def speech_scores(texts: pd.Series, sources: pd.Series, lexicons: dict) -> np.ndarray:
    """(n, 2) raw valence and arousal: sum of lexicon scores / words, negated words set to 0."""
    out = np.zeros((len(texts), 2))
    for i, (text, source) in enumerate(zip(texts.fillna(""), sources)):
        lang = LANGUAGE.get(source, "en")
        lex_v, lex_a = lexicons[lang]["valence"], lexicons[lang]["arousal"]
        neg = NEGATIONS[lang]
        n_words, v, a = 0, 0.0, 0.0
        for clause in CLAUSE.split(str(text).lower().replace("n't", " not ")):
            negated = False
            for word in WORD.findall(clause):
                n_words += 1
                if word in neg:
                    negated = True
                    continue
                if not negated:
                    v += lex_v.get(word, 0.0)
                    a += lex_a.get(word, 0.0)
        if n_words:
            out[i] = v / n_words, a / n_words
    return out


@dataclass
class SeedLexiconModel:
    """Lexicons + stored calibration; `partner` (cfinal) is averaged in for seed_cfinal."""

    name: str
    lexicons: dict
    stats: dict  # per language and target: (mean, std) of the raw score
    source_mean: dict  # per target and source: output mean
    out_std: dict  # per target: output spread
    partner: str | None = None  # model.json of the model averaged in, relative to the project
    partner_stats: dict | None = None  # per target: (mean, std) of the partner's predictions

    def required_columns(self) -> list[str]:
        cols = ["id", "clean_text", "source"]
        if self.partner:
            cols += [c for c in EmotionIndexModel.load(PROJECT_ROOT / self.partner).required_columns() if c not in cols]
        return cols

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        raw = speech_scores(df["clean_text"], df["source"], self.lexicons)
        lang = df["source"].map(LANGUAGE).fillna("en").to_numpy()
        out = {"id": df["id"].to_numpy()}
        partner = EmotionIndexModel.load(PROJECT_ROOT / self.partner).predict(df) if self.partner else None
        for j, target in enumerate(TARGETS):
            col = SUBMISSION_COLUMNS[j + 1]
            z = np.zeros(len(df))
            for lg, (m, s) in self.stats[target].items():
                z[lang == lg] = (raw[lang == lg, j] - m) / s
            mean = df["source"].map(self.source_mean[target]).to_numpy()
            if partner is not None:
                pm, ps = self.partner_stats[target]
                z = (z + (partner[col].to_numpy() - pm) / ps) / 2
                z /= self.partner_stats[f"{target}_blend_std"]
            out[col] = np.clip(mean + self.out_std[target] * z, 0.0, 1.0)
        return pd.DataFrame(out)

    def save(self, path: Path) -> Path:
        state = {"kind": "seed_lexicon", **self.__dict__}
        Path(path).write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        return Path(path)

    @classmethod
    def load(cls, path: Path) -> "SeedLexiconModel":
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        state.pop("kind")
        return cls(**state)


def load_test(columns: list[str], template: pd.DataFrame) -> pd.DataFrame:
    path = config.RAW_DIR / config.TEST_FILE
    df = pd.concat(pd.read_csv(path, usecols=columns, chunksize=CHUNK), ignore_index=True)
    numeric = [c for c in columns if c not in ("id", "clean_text", "source", "date")]
    df[numeric] = df[numeric].astype("float32").astype("float64")  # as in predict.preprocess
    return df.set_index("id").reindex(template["id"]).reset_index()


def write_candidate(model: SeedLexiconModel, test: pd.DataFrame, template: pd.DataFrame) -> pd.DataFrame:
    with RunLogger(f"emotion-index-{model.name}") as run:
        pred = model.predict(test)[list(template.columns)]
        check_submission(pred, template)
        run.config({"kind": "seed_lexicon", "partner": model.partner, "speeches": SPEECHES_PER_LANGUAGE,
                    "dim": DIM, "window": WINDOW})
        model.save(run.model_dir / "model.json")
        path = run.results_dir / f"submission_{model.name}.csv"
        pred.to_csv(path, index=False, float_format=FLOAT_FORMAT)
        SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
        (SUBMISSIONS_DIR / f"{model.name}.csv").write_bytes(path.read_bytes())
        run.log(f"submit   : {model.name}.csv (format OK)")
        run.done()
    return pred


def main() -> None:
    template = pd.read_csv(config.RAW_DIR / TEMPLATE_FILE)
    cfinal_path = latest_model_path("cfinal")
    cfinal = EmotionIndexModel.load(cfinal_path)
    with RunLogger("seed-lexicon-training") as run:
        start = time.time()
        corpus = sample_corpus(config.RAW_DIR / config.TRAIN_FILE, run)
        lexicons: dict = {}
        for lang, texts in corpus.items():
            vocab, w = word_vectors(texts, run, lang)
            lexicons[lang] = {t: induce_lexicon(vocab, w, lang, t, run) for t in TARGETS}
        run.log(f"lexicons trained in {time.time() - start:.0f} s")
        run.done()

    columns = list(dict.fromkeys(["id", "clean_text", "source", *cfinal.required_columns()]))
    test = load_test(columns, template)
    base = cfinal.predict(test)
    raw = speech_scores(test["clean_text"], test["source"], lexicons)
    lang = test["source"].map(LANGUAGE).to_numpy()
    stats = {t: {lg: (float(raw[lang == lg, j].mean()), float(raw[lang == lg, j].std())) for lg in ("fr", "en")}
             for j, t in enumerate(TARGETS)}
    source_mean = {t: base[SUBMISSION_COLUMNS[j + 1]].groupby(test["source"]).mean().to_dict()
                   for j, t in enumerate(TARGETS)}
    out_std = {t: float(base[SUBMISSION_COLUMNS[j + 1]].std()) for j, t in enumerate(TARGETS)}
    pure = SeedLexiconModel("seed_lexicon", lexicons, stats, source_mean, out_std)
    write_candidate(pure, test, template)

    partner_stats: dict = {}
    for j, t in enumerate(TARGETS):
        col = SUBMISSION_COLUMNS[j + 1]
        p = base[col].to_numpy()
        z = np.zeros(len(test))
        for lg, (m, s) in stats[t].items():
            z[lang == lg] = (raw[lang == lg, j] - m) / s
        partner_stats[t] = (float(p.mean()), float(p.std()))
        partner_stats[f"{t}_blend_std"] = float(((z + (p - p.mean()) / p.std()) / 2).std())
    blend = SeedLexiconModel("seed_cfinal", lexicons, stats, source_mean, out_std,
                             partner=str(cfinal_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                             partner_stats=partner_stats)
    write_candidate(blend, test, template)

    others = {"cfinal": base}
    for name in ("cv_xgboost",):
        others[name] = pd.read_csv(SUBMISSIONS_DIR / f"{name}.csv")
    for name in ("seed_lexicon", "seed_cfinal"):
        sub = pd.read_csv(SUBMISSIONS_DIR / f"{name}.csv")
        print(name, {f"{t} vs {o}": round(float(np.corrcoef(sub[SUBMISSION_COLUMNS[j + 1]],
                                                          f[SUBMISSION_COLUMNS[j + 1]])[0, 1]), 3)
                     for j, t in enumerate(TARGETS) for o, f in others.items()})


if __name__ == "__main__":
    main()
