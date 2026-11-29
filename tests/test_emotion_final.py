"""Regression checks for the final two-axis model and preserved exports."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.models.emotion_estimation.confidence import concentration, gaussian_confidence
from src.models.emotion_estimation.config import EPSILON, EXPORT_NAME, RECIPES, EmotionEstimationConfig
from src.models.emotion_estimation.feature_selection import feature_weights, select_representatives
from src.models.emotion_estimation.neighbors import (
    build_index, neighbor_profile, retrieve_neighbors, unique_query_neighbors,
)
from src.models.emotion_estimation.pipeline import assemble, check_checkpoint_ids, scores_only
from src.models.emotion_estimation.prediction import fuse
from src.models.emotion_estimation.preprocessing import contextual_evidence, fit_space, speech_groups, split_development, transform
from src.models.emotion_estimation.references import reference_budget, select_references
from src.models.emotion_estimation.statistical import lexical_signals, symmetric_moments


class FinalEmotionTests(unittest.TestCase):
    def test_grouped_debug_split_is_reproducible(self) -> None:
        ids = pd.Series([str(i) for i in range(10)])
        texts = pd.Series(["Hello World", " hello\n  WORLD "] + [f"speech {i}" for i in range(8)])
        groups = speech_groups(ids, texts)
        self.assertEqual(groups[0], groups[1])
        development, validation = split_development(groups)
        np.testing.assert_array_equal(split_development(groups)[1], validation)
        self.assertFalse(set(groups[development]) & set(groups[validation]))

    def test_standardization_uses_development_median_and_retains_zero(self) -> None:
        train = pd.DataFrame({"ctx_x": [0., 2., 6., np.nan], "ctx_const": 1.})
        fitted, scaled, _ = fit_space(train, train.columns.tolist())
        self.assertEqual(fitted["features"], ["ctx_x"])
        fitted.update(recipe={"clip": 0}, weights=np.ones(1), pca=PCA().fit(scaled),
                      scaler_features=["ctx_x"], representative_indices=np.array([0]), n_components=1)
        actual = transform(pd.DataFrame({"ctx_x": [0., np.nan, 1e6]}), fitted)
        np.testing.assert_allclose(actual[:2], fitted["pca"].transform(scaled[:2]))
        self.assertEqual(fitted["medians"]["ctx_x"], 2.)

    def test_weighted_signals_and_confidence_when_nrc_disappears(self) -> None:
        data = pd.DataFrame({"id": ["x", "y"], "source": ["s", "s"],
                             "nrc_hit_count_log": [0., np.log1p(5)], "nrc_word_coverage": [0., .4],
                             "nrc_V_mean": [.5, .7], "nrc_A_mean": [.5, .6],
                             "nrc_V_std": [0., .1], "nrc_A_std": [0., .1]})
        for axis, mean in (("V", .7), ("A", .6)):
            for field, values in {"min": [0., mean - .1], "max": [0., mean + .1],
                                  "q10": [0., mean - .1], "median": [.5, mean], "q90": [0., mean + .1],
                                  "mean_abs_neutral": [0., mean - .5]}.items():
                data[f"nrc_{axis}_{field}"] = values
        result = lexical_signals(data)
        self.assertTrue(pd.isna(result.at[0, "V_weighted"]))
        self.assertEqual(result.at[0, "V_original_mean"], .5)
        self.assertEqual(result.at[0, "C_V"], 0.)
        self.assertAlmostEqual(result.at[1, "V_weighted"], .7 + .01 / 1.2)
        self.assertFalse(result.at[1, "V_weighted_variance_exact"])

    def test_weighted_bounds_against_actual_token_moments(self) -> None:
        samples = np.random.default_rng(98).uniform(size=(250, 11))
        samples = np.vstack((samples, .5 * samples, .5 + .5 * samples, np.full((1, 11), .25)))
        args = (samples.mean(axis=1), samples.std(axis=1), np.abs(samples - .5).mean(axis=1),
                samples.min(axis=1), samples.max(axis=1), np.full(len(samples), 11.))
        for beta in (0., 1., 2., 4., 8.):
            weight = 1 + beta * np.abs(samples - .5)
            mean = (weight * samples).sum(axis=1) / weight.sum(axis=1)
            variance = (weight * (samples - mean[:, None])**2).sum(axis=1) / weight.sum(axis=1)
            result = symmetric_moments(*args, beta)
            for name, truth in (("mean", mean), ("variance", variance)):
                self.assertTrue((result[f"{name}_lower"] <= truth + 1e-12).all())
                self.assertTrue((result[f"{name}_upper"] >= truth - 1e-12).all())
            np.testing.assert_allclose(result["effective_n"], weight.sum(axis=1)**2 / (weight**2).sum(axis=1))
            np.testing.assert_allclose(result["mean"][250:], mean[250:])

    def test_gaussian_zero_dispersion_requires_lexical_evidence(self) -> None:
        tokens = np.array([0., 1., 20., 20.])
        probability = concentration(np.array([0., 0., .10, .20]), tokens, .10)
        self.assertTrue(np.isnan(probability[0]))
        self.assertEqual(probability[1], 1.)
        self.assertAlmostEqual(probability[2], .6826894921370859)
        self.assertLess(probability[3], probability[2])
        confidence = gaussian_confidence(probability, np.array([0., .2, .8, .8]), tokens)
        self.assertAlmostEqual(confidence[1], .2 / 6)
        self.assertEqual(confidence[0], 0.)

    def test_two_or_three_hits_have_identified_weighted_variance(self) -> None:
        for sample in (np.array([.24, .81]), np.array([.15, .58, .74])):
            arguments = [sample.mean(), sample.std(), np.abs(sample - .5).mean(),
                         sample.min(), sample.max(), len(sample)]
            result = symmetric_moments(*(np.array([value]) for value in arguments), 2.)
            weights = 1 + 2 * np.abs(sample - .5)
            center = np.average(sample, weights=weights)
            self.assertTrue(result["mean_exact"][0])
            self.assertTrue(result["variance_exact"][0])
            self.assertAlmostEqual(result["mean"][0], center)
            self.assertAlmostEqual(result["variance"][0], np.average((sample - center)**2, weights=weights))

    def test_pearson_clusters_inverse_duplicates_before_pca(self) -> None:
        x = np.array([-2., -1., 0., 1., 2.])
        y = x**2
        values = np.column_stack((x, -x, y))
        indices, pearson, clusters = select_representatives(values, ["a", "b", "c"], .2)
        np.testing.assert_array_equal(indices, [0, 2])
        self.assertAlmostEqual(pearson.loc["a", "b"], -1.)
        self.assertEqual(clusters.loc[0, "cluster"], clusters.loc[1, "cluster"])
        raw, weights = feature_weights(values[:, indices], y, "pearson")
        self.assertAlmostEqual(weights.mean(), 1.)
        self.assertGreater(raw[1], raw[0])

    def test_context_requires_more_than_documented_defaults(self) -> None:
        frame = pd.DataFrame({"ctx_arousal_mean_positive": [.5, .5, .6, np.nan],
                              "en_thanks_density": [0., .1, 0., np.nan]})
        np.testing.assert_array_equal(contextual_evidence(frame, frame.columns.tolist()),
                                      [False, True, True, False])

    def test_final_reference_budget_and_arousal_minimum_evidence(self) -> None:
        self.assertEqual(reference_budget(8214), 1294)
        self.assertEqual(reference_budget(869896), 137040)
        data = pd.DataFrame({"id": list("abcde"), "source": ["s1", "s1", "s2", "s2", "s1"],
                             "nrc_word_coverage": [.5, .5, .5, .2, .5],
                             "nrc_matched_tokens": [5, 5, 5, 5, 4],
                             "A_weighted": [.23, .53, .73, .10, .90],
                             "C_A": [.8, .75, .8, .95, .95],
                             "A_gaussian_probability": [.8, .75, .8, .95, .95]})
        bank, report = select_references(data, RECIPES[1], 3, np.ones(len(data), dtype=bool))
        self.assertEqual(set(bank["id"]), set("abc"))
        self.assertEqual(report["strategy"], "R4_70_gaussian")

    def test_duplicate_queries_preserve_neighbors_and_zero_distance_weights(self) -> None:
        space = np.array([[0., 0.], [1., 1.], [1., 1.], [4., 4.]])
        ids = np.array(list("abcd"))
        query = np.array([[1., 1.], [2., 2.], [1., 1.]])
        query_ids = np.array(list("xyz"))
        model = {"reference_space": space, "reference_ids": ids, "index": build_index(space, 1),
                 "reference_scores": np.array([.3, .4, .8, .65]),
                 "reference_confidence": np.array([.8, .5, .8, .6]), "recipe": {"k": 3, "power": 3.}}
        expected = retrieve_neighbors(space, ids, query, query_ids, 3, 2, model["index"])
        expected = neighbor_profile(expected.indices, expected.distances, model["reference_scores"],
                                    model["reference_confidence"], 3, 3., EPSILON)
        pd.testing.assert_frame_equal(expected, unique_query_neighbors(
            model, query, query_ids, EmotionEstimationConfig(knn_workers=1),
        ))
        self.assertEqual(expected.at[0, "nearest_distance"], 0.)

    def test_adaptive_fusion_distinguishes_context_and_neutral_fallback(self) -> None:
        frame = pd.DataFrame({"stat": [np.nan, np.nan, .4, .4, .4], "context": .8,
                              "nrc_matched_tokens": [0, 0, 5, 20, 5], "neighbor_count": 3,
                              "nearest_distance": [1., 1., 1., 1., 4.], "nearest_distance_scale": 1.,
                              "nrc_word_coverage": [.0, .0, .5, .8, .5]})
        result = fuse(frame, pd.Series([0., 0., .2, .2, .2]), pd.Series([.4, .03, .4, .4, .4]))
        self.assertEqual(result.at[0, "prediction"], .8)
        self.assertEqual(result.at[1, "prediction"], .5)
        self.assertTrue(result.at[1, "neutral_fallback"])
        self.assertFalse(result.at[0, "neutral_fallback"])
        self.assertGreater(result.at[2, "context_weight"], result.at[3, "context_weight"])
        self.assertEqual(result.at[4, "prediction"], .4)

    def test_reassembling_preserves_existing_csv_and_rejects_different_scores(self) -> None:
        batch = pd.DataFrame({"id": pd.Series(["003", "001"], dtype="string"),
                              "V_weighted_prediction": [.4, .6], "A_weighted_prediction": [.3, .5]})
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "batch.parquet"
            target = root / EXPORT_NAME
            original = scores_only(batch)
            original.to_csv(target, index=False, float_format="%.8f")
            content = target.read_bytes()
            batch.to_parquet(path, index=False)
            result = assemble([path], root, pd.Index(batch["id"]))
            self.assertEqual(result["max_absolute_delta_to_existing"], 0.)
            self.assertEqual(target.read_bytes(), content)
            with self.assertRaises(ValueError):
                check_checkpoint_ids(batch["id"], batch.iloc[::-1])
            batch.assign(V_weighted_prediction=.99).to_parquet(path, index=False)
            with self.assertRaises(ValueError):
                assemble([path], root, pd.Index(batch["id"]))
            self.assertEqual(target.read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
