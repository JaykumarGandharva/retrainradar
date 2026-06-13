import random
import unittest

from retrainradar.drift.detectors import (
    DriftMethod,
    detect,
    ks_statistic,
    population_stability_index,
)


class PSITests(unittest.TestCase):
    def test_identical_distributions_score_near_zero(self):
        rng = random.Random(1)
        data = [rng.gauss(0, 1) for _ in range(2000)]
        # split one sample in two — same distribution, PSI should be tiny
        psi = population_stability_index(data[:1000], data[1000:])
        self.assertLess(psi, 0.05)

    def test_shifted_distribution_scores_high(self):
        rng = random.Random(2)
        ref = [rng.gauss(0, 1) for _ in range(2000)]
        cur = [rng.gauss(3, 1) for _ in range(2000)]  # mean shifted by 3 sigma
        self.assertGreater(population_stability_index(ref, cur), 0.5)

    def test_empty_bins_do_not_explode(self):
        # current sample lands entirely outside the reference range
        ref = list(range(100))
        cur = [1000.0] * 100
        psi = population_stability_index(ref, cur)
        self.assertTrue(psi == psi and psi != float("inf"))  # finite, not NaN

    def test_too_few_samples_raises(self):
        with self.assertRaises(ValueError):
            population_stability_index([1, 2, 3], [4, 5, 6], bins=10)


class KSTests(unittest.TestCase):
    def test_identical_samples_score_zero(self):
        data = list(range(100))
        self.assertEqual(ks_statistic(data, data), 0.0)

    def test_disjoint_supports_score_one(self):
        self.assertAlmostEqual(ks_statistic(list(range(100)), list(range(100, 200))), 1.0)

    def test_empty_population_raises(self):
        with self.assertRaises(ValueError):
            ks_statistic([], [1, 2])


class DetectTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(7)
        self.ref = {
            "stable": [rng.gauss(0, 1) for _ in range(1000)],
            "drifting": [rng.gauss(0, 1) for _ in range(1000)],
        }
        self.cur = {
            "stable": [rng.gauss(0, 1) for _ in range(1000)],
            "drifting": [rng.gauss(2.5, 1) for _ in range(1000)],
        }

    def test_only_drifting_feature_is_flagged(self):
        report = detect(self.ref, self.cur, method=DriftMethod.PSI)
        flagged = {f.feature for f in report.drifted}
        self.assertIn("drifting", flagged)
        self.assertNotIn("stable", flagged)

    def test_max_severity_tracks_worst_feature(self):
        report = detect(self.ref, self.cur)
        worst = max(report.features, key=lambda f: f.severity)
        self.assertEqual(worst.feature, "drifting")
        self.assertEqual(report.max_severity, worst.severity)

    def test_severity_is_bounded(self):
        report = detect(self.ref, self.cur, method=DriftMethod.KS)
        for f in report.features:
            self.assertGreaterEqual(f.severity, 0.0)
            self.assertLessEqual(f.severity, 1.0)

    def test_no_shared_features_raises(self):
        with self.assertRaises(ValueError):
            detect({"a": [1, 2]}, {"b": [3, 4]})


if __name__ == "__main__":
    unittest.main()
