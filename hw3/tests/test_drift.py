"""Проверки бонуса B1: метрики, извлечение и детектор дрифта."""

import math
import unittest
from unittest.mock import patch

import torch

from bonus.b1_drift.drift_detector import DriftDetector
from bonus.b1_drift.drift_metrics import (
    cosine_centroid_distance, mmd_rbf, sliced_wasserstein_distance,
)
from bonus.b1_drift.embeddings_extractor import extract_embeddings
from modules.transformer import TransformerEncoder


class DriftTests(unittest.TestCase):
    def test_mmd_matches_direct_kernel_and_median(self):
        x = torch.tensor([[0., 0.], [1., 2.]], dtype=torch.float64)
        y = torch.tensor([[2., 1.], [3., 4.], [5., 1.]], dtype=torch.float64)
        z = torch.cat((x, y))
        squared = torch.cdist(z, z).square()
        upper = squared[torch.triu_indices(5, 5, offset=1).unbind()]
        gamma = 1 / (2 * upper.median())
        for g in (.2, gamma):
            expected = (torch.exp(-g * torch.cdist(x, x).square()).mean()
                        - 2*torch.exp(-g * torch.cdist(x, y).square()).mean()
                        + torch.exp(-g * torch.cdist(y, y).square()).mean())
            torch.testing.assert_close(mmd_rbf(x, y, g), expected)
        torch.testing.assert_close(mmd_rbf(x, y), mmd_rbf(x, y, gamma))
        torch.testing.assert_close(mmd_rbf(x, y), mmd_rbf(y, x))
        self.assertAlmostEqual(mmd_rbf(x, x).item(), 0, places=12)
        self.assertEqual(mmd_rbf(torch.zeros(2, 3), torch.zeros(1, 3)).item(), 0)

    def test_cosine_centroids(self):
        x = torch.tensor([[1., 0.], [3., 0.]])
        self.assertAlmostEqual(cosine_centroid_distance(x, x).item(), 0)
        self.assertAlmostEqual(cosine_centroid_distance(x, -x).item(), 2)
        self.assertAlmostEqual(cosine_centroid_distance(x, torch.tensor([[0., 1.]])).item(), 1)

    def test_swd_unequal_sizes_and_rng(self):
        # В одном измерении направления равны +/-1. Линейные квантильные
        # функции [0,2] и [3,4,5] отличаются константой 3.
        x = torch.tensor([[0.], [2.]], dtype=torch.float64)
        y = torch.tensor([[3.], [4.], [5.]], dtype=torch.float64)
        state = torch.random.get_rng_state().clone()
        distance = sliced_wasserstein_distance(x, y, 20, seed=3)
        self.assertEqual(distance.dtype, torch.float64)
        self.assertEqual(distance.ndim, 0)
        self.assertAlmostEqual(distance.item(), 3)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        torch.testing.assert_close(distance, sliced_wasserstein_distance(y, x, 20, seed=3))
        self.assertEqual(sliced_wasserstein_distance(x, x, seed=5).item(), 0)
        self.assertAlmostEqual(sliced_wasserstein_distance(torch.tensor([[0.]]), torch.tensor([[2.], [4.]]), seed=1).item(), 3)

    def test_metric_input_validation(self):
        for metric in (mmd_rbf, cosine_centroid_distance, sliced_wasserstein_distance):
            for x, y in [(torch.ones(3), torch.ones(3, 1)),
                         (torch.ones(3, 2), torch.ones(3, 1)),
                         (torch.ones(0, 2), torch.ones(3, 2)),
                         (torch.ones(3, 2), torch.ones(0, 2))]:
                with self.assertRaises(ValueError):
                    metric(x, y)
        with self.assertRaises(ValueError):
            sliced_wasserstein_distance(torch.ones(2, 3), torch.ones(2, 3), n_projections=0)

    def test_embedding_modes_and_exception_restore(self):
        model = TransformerEncoder(20, 8, 2, 16, 1, 12, dropout=.3).train()
        ids = torch.tensor([[2, 3, 0], [0, 0, 0]])
        mask = ids != 0
        mean = extract_embeddings(model, ids, mask)
        self.assertTrue(model.training)
        self.assertFalse(mean.requires_grad)
        self.assertEqual(mean.shape, (2, 8))
        self.assertEqual(mean[1].count_nonzero().item(), 0)
        torch.testing.assert_close(mean, extract_embeddings(model, ids, mask))
        padded = torch.nn.functional.pad(ids, (0, 2))
        torch.testing.assert_close(mean, extract_embeddings(model, padded, padded != 0), atol=1e-6, rtol=1e-5)
        model.eval()
        with torch.no_grad():
            expected = model(ids, mask)[:, 0]
        torch.testing.assert_close(extract_embeddings(model, ids, mask, pooling="cls"), expected)
        self.assertFalse(model.training)
        model.train()
        with patch.object(model, "forward", side_effect=RuntimeError("failure")):
            with self.assertRaises(RuntimeError):
                extract_embeddings(model, ids, mask)
        self.assertTrue(model.training)
        with self.assertRaises(ValueError):
            extract_embeddings(model, ids, mask, "bad")

    def test_detector_first_window_strict_threshold_and_full_scan(self):
        detector = DriftDetector(window_size=4, step=2, threshold=0, metric_kwargs={"gamma": 1})
        with self.assertRaises(RuntimeError):
            detector.detect(torch.zeros(4, 2))
        detector.fit(torch.zeros(8, 2))
        self.assertFalse(detector.detect(torch.zeros(10, 2))["drift_detected"])
        stream = torch.cat((torch.zeros(4, 2), torch.ones(4, 2)))
        result = detector.detect(stream)
        self.assertEqual(result["drift_index"], 2)
        self.assertEqual(len(result["distances"]), 3)
        self.assertEqual(detector.detect(torch.zeros(3, 2)),
                         {"drift_detected": False, "drift_index": None, "distances": [], "threshold": 0.})
        equal = DriftDetector(window_size=4, threshold=.5)
        equal.fit(torch.zeros(4, 2))
        with patch.object(equal, "_compute_distance", return_value=.5):
            self.assertFalse(equal.detect(torch.ones(4, 2))["drift_detected"])
        for invalid in (torch.zeros(4), torch.zeros(4, 3)):
            with self.assertRaises(ValueError):
                detector.detect(invalid)

    def test_adaptive_threshold_population_std_and_tail(self):
        detector = DriftDetector(window_size=2)
        reference = torch.arange(14, dtype=torch.float64).reshape(7, 2)
        with patch.object(detector, "_compute_distance", side_effect=[1., 2., 3.]) as distance:
            detector.fit(reference)
            self.assertEqual(distance.call_count, 3)
            for call in distance.call_args_list:
                self.assertEqual(call.args[0].shape, (2, 2))
                self.assertLess(call.args[1].max().item(), 12)
        self.assertAlmostEqual(detector._fitted_threshold, 2 + 3*math.sqrt(2/3))
        two_windows = DriftDetector(window_size=2)
        with patch.object(two_windows, "_compute_distance", return_value=.25):
            two_windows.fit(reference[:4])
        self.assertEqual(two_windows._fitted_threshold, .25)
        with self.assertRaises(ValueError):
            DriftDetector(window_size=2).fit(reference[:3])


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
