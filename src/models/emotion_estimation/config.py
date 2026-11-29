"""Restored symmetric NRC and contextual model settings."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.config import PROJECT_ROOT

FULL_TRAIN_ROWS = 869_896
FULL_TEST_ROWS = 372_812
DEBUG_SIZE = 10_000
DEBUG_SEED = 2718
PRIOR_DEBUG_SEED = 42
CALIBRATION_SEED = 3173
CALIBRATION_SIZE = 1500
REFERENCE_MIN_TOKENS = 5
REFERENCE_FLOOR = .80
R4_MIN_COVERAGE = .30
R4_INTERVAL_WIDTH = .20
EPSILON = 1e-8
CONFIDENCE_K = 5.
GAUSSIAN_WINDOW = .10
GAUSSIAN_WINDOWS = (.05, .10, .15)
GAUSSIAN_CUTS = (.60, .70, .80, .90)
PCA_THRESHOLDS = (.90, .95, .99)
ADAPTIVE_MAX = .75
ADAPTIVE_SCALE = .10
CONTEXT_ONLY_MIN_QUALITY = .05
FAR_DISTANCE_RATIO = 3.
NEUTRAL_SCORE = .5
LENGTH_FEATURE = "log_n_words"
AXES = ("V", "A")
TARGET_COLUMNS = {"V": "valence_chunk_weight", "A": "arousal_chunk_weight"}
EXPORT_NAME = "predictions_full.csv"
DIAGNOSTICS_NAME = "predictions_diagnostics.parquet"

VALENCE_FEATURES = """
ctx_negative_high_arousal_fraction ctx_positive_high_arousal_fraction
ctx_extreme_negative_fraction ctx_extreme_positive_fraction ctx_high_arousal_fraction
ctx_valence_std_high_arousal ctx_arousal_mean_negative ctx_arousal_mean_positive
ctx_valence_abs_neutral_q90 ctx_arousal_abs_neutral_q90 ctx_lexical_emotional_magnitude_mean
ctx_valence_abs_adjacent_change ctx_arousal_abs_adjacent_change ctx_emotional_run_mean
ctx_emotional_run_max ctx_emotional_word_density_first_third ctx_emotional_word_density_last_third
ctx_emotional_first_last_gap ctx_negation_scope_hit_fraction ctx_negation_scope_positive_fraction
ctx_negation_scope_negative_fraction ctx_negation_scope_valence_mean ctx_negation_scope_arousal_mean
ctx_intensifier_scope_hit_fraction ctx_intensifier_scope_magnitude_mean
ctx_before_exclamation_arousal_mean ctx_after_question_valence_mean ctx_mixed_valence_local_fraction
""".split()
AROUSAL_FEATURES = """
en_conditional_density en_contrast_density en_negative_frame_density en_thanks_density
en_cooperation_density en_negation_last_third en_hedge_last_third
ctx_positive_high_arousal_fraction ctx_extreme_negative_fraction ctx_high_arousal_fraction
ctx_emotional_word_density_first_third ctx_negation_scope_negative_fraction en_negation_density
en_hedging_density en_certainty_density en_positive_frame_density en_intensifier_density
en_question_sentence_fraction en_exclamation_sentence_fraction ctx_negative_high_arousal_fraction
ctx_extreme_positive_fraction ctx_valence_abs_neutral_q90 ctx_arousal_abs_neutral_q90
ctx_valence_abs_adjacent_change ctx_arousal_abs_adjacent_change ctx_emotional_run_max
ctx_negation_scope_hit_fraction ctx_mixed_valence_local_fraction
""".split()
FEATURES_BY_AXIS = {"V": VALENCE_FEATURES, "A": AROUSAL_FEATURES}
NEUTRAL_CONTEXT_DEFAULTS = frozenset({
    "ctx_arousal_mean_negative", "ctx_arousal_mean_positive",
    "ctx_negation_scope_valence_mean", "ctx_negation_scope_arousal_mean",
    "ctx_before_exclamation_arousal_mean", "ctx_after_question_valence_mean",
})


@dataclass(frozen=True)
class Recipe:
    """A validated per-axis geometry and neighbor aggregation."""

    axis: str
    estimator: str
    bank: str
    clip: int
    k: int
    power: float
    pca: float
    extremes_beta: float
    clustering_cut: float
    association: Literal["pearson", "spearman"]


RECIPES = (
    Recipe("V", "V_weighted", "S2_gaussian", 0, 5, 3., .90, 1., .20, "pearson"),
    Recipe("A", "A_weighted", "R4_70_gaussian", 2, 3, 3., .99, 2., .40, "spearman"),
)
ESTIMATORS = tuple(recipe.estimator for recipe in RECIPES)
MODEL_VERSION = 3


class EmotionEstimationConfig(BaseSettings):
    """Operational settings with separate default output directories by mode."""

    model_config = SettingsConfigDict(env_prefix="EMOTION_ESTIMATION_", extra="ignore",
                                      env_file=PROJECT_ROOT / ".env")

    mode: Literal["DEBUG", "FULL"] = "DEBUG"
    train_path: Path = PROJECT_ROOT.parent / "x_train_final.csv"
    test_path: Path = PROJECT_ROOT.parent / "x_test_final.csv"
    output_dir: Path | None = None
    csv_chunksize: int = Field(default=50_000, gt=0)
    full_prediction_batch_size: int = Field(default=8192, gt=0)
    knn_workers: int = Field(default=8, gt=0)
    knn_query_batch_size: int = Field(default=2048, gt=0)

    @property
    def directory(self) -> Path:
        return self.output_dir or PROJECT_ROOT / "outputs" / "emotion_estimation" / self.mode.lower()
