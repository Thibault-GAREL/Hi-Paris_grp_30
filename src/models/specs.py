# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Candidate emotion indices, one name per idea, so every submission is traceable.

Each candidate changes ONE thing compared with the previous one. With 10 leaderboard
submissions and no labels, this is what makes a score change interpretable.

Feature families (see Features_dictionary_EN_FR.xlsx):
    B: NRC VAD lexicon on the English text      H: lexicon in context (negation, ...)
    G: discourse markers on the English text     A: style and punctuation (source text)
"""

from __future__ import annotations

from src.models.emotion_index import EmotionIndexModel, TargetIndex

# --- Valence building blocks ------------------------------------------------
V_LEX = "nrc_V_mean"
# VADER-style negation rule (Hutto & Gilbert 2014): a word right after a negation has
# its distance to neutral reversed and damped by 0.74. A share f of the hits sits in
# negation scope with mean valence m, so the corrected mean is V - f * 1.74 * (m - 0.5).
# Without negation, m is stored as 0.5, so the correction is exactly 0.
V_LEX_NEG = "nrc_V_mean - 1.74 * ctx_negation_scope_hit_fraction * (ctx_negation_scope_valence_mean - 0.5)"
V_POLARITY = "ctx_extreme_positive_fraction - ctx_extreme_negative_fraction"  # H
V_BALANCE = "nrc_V_fraction_above_060 - nrc_V_fraction_below_040"  # B
V_FRAMING = "en_positive_frame_density - en_negative_frame_density"  # G
V_SOCIAL = "en_thanks_density - en_confrontation_density"  # G

# --- Arousal building blocks ------------------------------------------------
A_LEX = "nrc_A_mean"
A_HIGH = "ctx_high_arousal_fraction"  # identical to nrc_A_fraction_above_060
A_ANGER = "ctx_negative_high_arousal_fraction"  # negative AND activating words
A_EXCLAIM = "exclamation_density"  # A, source-language punctuation
A_CONFRONT = "en_confrontation_density"  # G
A_INTENSITY = "en_intensifier_density + en_emphasis_density"  # G
# Richer cues (c7): what a contextual reader would also perceive.
V_FRAMING_NATIVE = "native_positive_frame_density - native_negative_frame_density"  # F
A_EXTREMITY = "nrc_V_mean_abs_neutral"  # B: distance of valence from neutral
A_MAGNITUDE = "ctx_lexical_emotional_magnitude_mean"  # H: distance from the V-A centre
A_ADDRESS = "en_pronoun_you_density"  # G: addressing the opponent directly
A_QUESTION = "question_density"  # A: rhetorical questions


def _model(
    name: str,
    valence: dict,
    arousal: dict,
    mode: str = "shrink",
    winsorize: bool = True,
    spread: tuple[float, float] = (1.0, 1.0),
    shape: str = "linear",
    weighting: str = "fixed",
) -> EmotionIndexModel:
    options = {"mode": mode, "winsorize": winsorize, "shape": shape, "weighting": weighting}
    return EmotionIndexModel(
        name=name,
        valence=TargetIndex(components=valence, anchor="nrc_V_mean", anchor_std="nrc_V_std",
                            spread=spread[0], **options),
        arousal=TargetIndex(components=arousal, anchor="nrc_A_mean", anchor_std="nrc_A_std",
                            spread=spread[1], **options),
    )


# Output spread chosen from the team's scale test (0.5x lexicon: 0.27 -> 0.18 in valence,
# 0.13 -> 0.08 in arousal). Solving the CCC formula gives a target 1.41x / 1.73x more
# spread than the lexicon; the R2 formula gives 1.25x / 1.58x. We take values between.
SPREAD = (1.3, 1.6)


CANDIDATES = {
    # Reference: what the groups at 0.27 / 0.13 most likely submitted. Kept exactly raw
    # (no clipping) so that it doubles as an end-to-end control of the pipeline.
    "c0_raw": lambda: _model("c0_raw", {V_LEX: 1}, {A_LEX: 1}, mode="none", winsorize=False),
    # H1 "short speeches are noise": Bayesian reliability shrinkage only.
    "c1_shrink": lambda: _model("c1_shrink", {V_LEX: 1}, {A_LEX: 1}),
    # H2 "short speeches are real interjections, long ones are flattened":
    # z-score within length deciles only.
    "c5_length_z": lambda: _model("c5_length_z", {V_LEX: 1}, {A_LEX: 1}, mode="length_z"),
    # Composite of all families without any length handling (aggregation only).
    "c6_all_families_raw": lambda: _model(
        "c6_all_families_raw",
        {V_LEX_NEG: 1, V_POLARITY: 1, V_BALANCE: 1, V_FRAMING: 1},
        {A_LEX: 1, A_HIGH: 1, A_ANGER: 1, A_EXCLAIM: 1, A_CONFRONT: 1, A_INTENSITY: 1},
        mode="none",
    ),
    # + negation rule (valence) / lexical arousal block (arousal).
    "c2_negation": lambda: _model(
        "c2_negation", {V_LEX_NEG: 1}, {A_LEX: 1, A_HIGH: 1, A_ANGER: 1}
    ),
    # + other lexicon views of polarity (B, H) / + intensity cues outside the lexicon.
    "c3_lexicon_block": lambda: _model(
        "c3_lexicon_block",
        {V_LEX_NEG: 1, V_POLARITY: 1, V_BALANCE: 1},
        {A_LEX: 1, A_HIGH: 1, A_ANGER: 1, A_EXCLAIM: 1, A_CONFRONT: 1, A_INTENSITY: 1},
    ),
    # Rich composite without shrinkage (shrinkage cost -0.01 on the leaderboard,
    # aggregation gained +0.02): every family that a contextual reader would perceive.
    "c7_rich_raw": lambda: _model(
        "c7_rich_raw",
        {V_LEX_NEG: 1, V_POLARITY: 1, V_BALANCE: 1, V_FRAMING: 1, V_FRAMING_NATIVE: 1, V_SOCIAL: 1},
        {A_LEX: 1, A_HIGH: 1, A_ANGER: 1, A_EXCLAIM: 1, A_CONFRONT: 1, A_INTENSITY: 1,
         A_EXTREMITY: 1, A_MAGNITUDE: 1, A_ADDRESS: 1, A_QUESTION: 1},
        mode="none",
    ),
    # c6 (best so far: 0.28 / 0.27) with the output widened to the target's scale.
    "c8_c6_spread": lambda: _model(
        "c8_c6_spread",
        {V_LEX_NEG: 1, V_POLARITY: 1, V_BALANCE: 1, V_FRAMING: 1},
        {A_LEX: 1, A_HIGH: 1, A_ANGER: 1, A_EXCLAIM: 1, A_CONFRONT: 1, A_INTENSITY: 1},
        mode="none",
        spread=SPREAD,
    ),
    # FINAL: best tested column of each leaderboard + widened output.
    #   valence = c6 composite (0.28, best; the extra valence cues of c7 gave 0.27)
    #   arousal = c7 composite (0.32, best; c6 gave 0.27)
    #   spread 1.3 / 1.6: near the optimum under both CCC and R2 readings of the scale test.
    "cfinal": lambda: _model(
        "cfinal",
        {V_LEX_NEG: 1, V_POLARITY: 1, V_BALANCE: 1, V_FRAMING: 1},
        {A_LEX: 1, A_HIGH: 1, A_ANGER: 1, A_EXCLAIM: 1, A_CONFRONT: 1, A_INTENSITY: 1,
         A_EXTREMITY: 1, A_MAGNITUDE: 1, A_ADDRESS: 1, A_QUESTION: 1},
        mode="none",
        spread=SPREAD,
    ),
    # cfinal with a Gaussian output shape (Thibault's idea), ONE change vs cfinal: same
    # order, mean and spread, but light tails. cfinal's composites are heavy-tailed
    # (excess kurtosis 7 in valence, 20 in arousal on the test), so a few extreme
    # interjections use up most of the spread and the bulk of the speeches is packed.
    "cfinal_gauss": lambda: _model(
        "cfinal_gauss",
        {V_LEX_NEG: 1, V_POLARITY: 1, V_BALANCE: 1, V_FRAMING: 1},
        {A_LEX: 1, A_HIGH: 1, A_ANGER: 1, A_EXCLAIM: 1, A_CONFRONT: 1, A_INTENSITY: 1,
         A_EXTREMITY: 1, A_MAGNITUDE: 1, A_ADDRESS: 1, A_QUESTION: 1},
        mode="none",
        spread=SPREAD,
        shape="gaussian",
    ),
    # cfinal + dilution correction, ONE change vs cfinal: deciles of length less spread
    # than the median decile are stretched around their own mean (long speeches regain
    # relief; interjections and decile means untouched). Rationale: the target is a
    # chunk-weighted mean, so it need not flatten with length like a word average does.
    "cfinal_lenexp": lambda: _model(
        "cfinal_lenexp",
        {V_LEX_NEG: 1, V_POLARITY: 1, V_BALANCE: 1, V_FRAMING: 1},
        {A_LEX: 1, A_HIGH: 1, A_ANGER: 1, A_EXCLAIM: 1, A_CONFRONT: 1, A_INTENSITY: 1,
         A_EXTREMITY: 1, A_MAGNITUDE: 1, A_ADDRESS: 1, A_QUESTION: 1},
        mode="length_expand",
        spread=SPREAD,
    ),
    # cfinal with measurement-model weights (lead 4), ONE change vs cfinal: each indicator
    # weighs its loading on the first principal axis instead of 1. PCA rewards indicators
    # that agree with each other; in arousal it nearly drops the form cues (exclamations,
    # "you", confrontation), which the leaderboard showed to be the useful ones. Factor
    # analysis was not kept: in arousal it is degenerate (Heywood case, uniqueness 0.002).
    "cfinal_pca1": lambda: _model(
        "cfinal_pca1",
        {V_LEX_NEG: 1, V_POLARITY: 1, V_BALANCE: 1, V_FRAMING: 1},
        {A_LEX: 1, A_HIGH: 1, A_ANGER: 1, A_EXCLAIM: 1, A_CONFRONT: 1, A_INTENSITY: 1,
         A_EXTREMITY: 1, A_MAGNITUDE: 1, A_ADDRESS: 1, A_QUESTION: 1},
        mode="none",
        spread=SPREAD,
        weighting="pca1",
    ),
    # Peak pooling (signal-processing view of the target): the target is a weighted mean over CHUNKS
    # of a speech, so a few intense passages can dominate it, while a mean over all words dilutes
    # them. ONE idea vs cfinal: add peak / robust statistics of the same lexicon, plus the share of
    # exclamative sentences. Chosen because they are the least covered by our scored files
    # (38-79 % of their variance lies outside the span of c0..cfinal), not by looking at any score.
    "c10_peaks": lambda: _model(
        "c10_peaks",
        {V_LEX_NEG: 1, V_POLARITY: 1, V_BALANCE: 1, V_FRAMING: 1,
         "nrc_V_median": 1, "nrc_V_max + nrc_V_min": 1},
        {A_LEX: 1, A_HIGH: 1, A_ANGER: 1, A_EXCLAIM: 1, A_CONFRONT: 1, A_INTENSITY: 1,
         A_EXTREMITY: 1, A_MAGNITUDE: 1, A_ADDRESS: 1, A_QUESTION: 1,
         "native_exclamation_sentence_fraction": 1, "nrc_A_q90": 1, "ctx_valence_abs_neutral_q90": 1},
        mode="none",
        spread=SPREAD,
    ),
    # c7 (richer cues) with the same widened output.
    "c9_rich_spread": lambda: _model(
        "c9_rich_spread",
        {V_LEX_NEG: 1, V_POLARITY: 1, V_BALANCE: 1, V_FRAMING: 1, V_FRAMING_NATIVE: 1, V_SOCIAL: 1},
        {A_LEX: 1, A_HIGH: 1, A_ANGER: 1, A_EXCLAIM: 1, A_CONFRONT: 1, A_INTENSITY: 1,
         A_EXTREMITY: 1, A_MAGNITUDE: 1, A_ADDRESS: 1, A_QUESTION: 1},
        mode="none",
        spread=SPREAD,
    ),
    # + discourse markers on the English text (G): framing words.
    "c4_all_families": lambda: _model(
        "c4_all_families",
        {V_LEX_NEG: 1, V_POLARITY: 1, V_BALANCE: 1, V_FRAMING: 1},
        {A_LEX: 1, A_HIGH: 1, A_ANGER: 1, A_EXCLAIM: 1, A_CONFRONT: 1, A_INTENSITY: 1},
    ),
}


def build(name: str) -> EmotionIndexModel:
    """Fresh, unfitted model for a candidate name."""
    if name not in CANDIDATES:
        raise KeyError(f"unknown candidate {name!r}, choose among {sorted(CANDIDATES)}")
    return CANDIDATES[name]()
