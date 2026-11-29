# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Central configuration of the project: paths, study periods and thresholds.

Every value can be overridden by an environment variable or a `.env` file with the
same name (pydantic-settings), for example `LLM_DISCOVERY_YEAR=2023`.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Config(BaseSettings):
    """All the knobs of the project in one place."""

    # --- Data ---------------------------------------------------------------
    # Organizers' files, kept where they were delivered. Confidential and gitignored.
    RAW_DIR: Path = PROJECT_ROOT / "Info"
    PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "2-processed"
    TRAIN_FILE: str = "x_train_final.csv"
    TEST_FILE: str = "x_test_final.csv"
    CORPUS_FILE: str = "corpus_text.parquet"
    # Italian Parliament, delivered apart: no id, no source, no target, 2006 to Sept 2022.
    ITALY_FILE: str = "x_Italia.csv"
    ITALY_CORPUS_FILE: str = "corpus_text_italia.parquet"
    # UK Commons and Italian Chamber rebuilt from 2016 to today with open data
    # (src/data/open_data.py): sources "uk_open" and "italia_open".
    OPEN_CORPUS_FILE: str = "corpus_text_open.parquet"
    FEATURES_FILE: str = "features.parquet"
    SAMPLE_FILE: str = "sample_x_test.csv"
    SUBMISSION_TEMPLATE: str = "y_test_sample.csv"
    TARGETS: list[str] = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
    CSV_CHUNKSIZE: int = 200_000

    # --- Unsupervised valence and arousal (deliverable 1) ----------------------
    # No label is given: the targets are estimated from the lexicon features only.
    # Main model (src/models/calibrated_lexicon.py): the NRC means, stretched around
    # their train average by one slope per language. Slopes from the probe
    # submissions of src/models/probes.py (R2 metric, 28 Nov).
    VAD_SLOPES: dict[str, dict[str, float]] = {
        "valence_chunks_weighted_mean": {"fr": 1.25, "en": 1.25},
        "arousal_chunks_weighted_mean": {"fr": 1.583, "en": 1.583},
    }
    VAD_CLIP: bool = True
    # Rejected experiment (src/models/vad_composite.py), kept to reproduce the paper:
    # empirical Bayes shrinkage then a rank-normal composite of 15 proxies.
    VAD_REVIEW_SAMPLE: int = 200_000
    VAD_QUANTILES: int = 1001
    VAD_MIN_LOADING: float = 0.05

    # --- LLM vocabulary study -------------------------------------------------
    # Parliaments studied. In the organizers' data, UK Commons stops in 2019 and the
    # Italian Parliament in September 2022, so both serve as pre-ChatGPT controls
    # (placebo test and flat reference line). "uk_open" and "italia_open" are the same
    # two chambers rebuilt from open data, 2016 to today, so they get the real test.
    LLM_SOURCES: list[str] = ["us_congress", "assemblee", "senat", "uk_commons", "italia", "uk_open", "italia_open"]
    LLM_FIRST_YEAR: int = 2012
    # Years used to fit the "no LLM" trend. ChatGPT was released on 30 Nov 2022.
    LLM_BASELINE_START: int = 2016
    LLM_BASELINE_END: int = 2022
    # Placebo: same test with a fake break, on years where no LLM existed.
    LLM_PLACEBO_BASELINE_START: int = 2012
    LLM_PLACEBO_BASELINE_END: int = 2016
    LLM_PLACEBO_YEARS: list[int] = [2017, 2018]
    # A year (or half-year) with fewer speeches is too noisy and is skipped.
    LLM_MIN_SPEECHES_PER_YEAR: int = 1_000
    LLM_MIN_SPEECHES_PER_HALF: int = 500
    # Data-driven discovery of excess words (train split), replicated on the test split.
    LLM_DISCOVERY_YEAR: int = 2024
    LLM_DISCOVERY_MIN_DF: int = 20
    LLM_DISCOVERY_MIN_DOCS: int = 30
    LLM_DISCOVERY_MIN_RATIO: float = 1.5
    LLM_DISCOVERY_MIN_Z: float = 4.0
    LLM_DISCOVERY_TOP_K: int = 15
    LLM_WORDS_PER_FIGURE: int = 8
    # Public releases drawn on the figures (annotation only, no attribution claim).
    LLM_MODEL_RELEASES: dict[str, str] = {
        "ChatGPT": "2022-11-30",
        "GPT-4": "2023-03-14",
        "Claude 3": "2024-03-04",
        "GPT-4o": "2024-05-13",
        "DeepSeek-R1": "2025-01-20",
        "GPT-5": "2025-08-07",
    }

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    def llm_study_params(self) -> dict:
        """Parameters of the LLM vocabulary study, as logged in MLflow."""
        return {k: v for k, v in self.model_dump().items() if k.startswith("LLM_")}


config = Config()
