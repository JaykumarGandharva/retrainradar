"""API tests. Skipped automatically where FastAPI isn't installed, so the core
suite stays green in minimal environments while still covering the HTTP layer
wherever the api extra is present.
"""

import random
import unittest

try:
    from fastapi.testclient import TestClient

    from retrainradar.api.app import create_app

    _HAS_API = True
except ImportError:
    _HAS_API = False


@unittest.skipUnless(_HAS_API, "fastapi not installed; run `pip install .[api]`")
class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app())
        rng = random.Random(3)
        cls.ref = {"x": [rng.gauss(0, 1) for _ in range(1000)]}
        cls.cur_stable = {"x": [rng.gauss(0, 1) for _ in range(1000)]}
        cls.cur_drift = {"x": [rng.gauss(3, 1) for _ in range(1000)]}

    def _payload(self, current, **overrides):
        body = {
            "reference": self.ref,
            "current": current,
            "retrain_cost": 1_000,
            "requests_per_cycle": 100_000,
            "value_per_correct": 1.0,
            "baseline_error_rate": 0.1,
        }
        body.update(overrides)
        return body

    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})

    def test_stable_data_recommends_wait(self):
        r = self.client.post("/evaluate", json=self._payload(self.cur_stable))
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["action"], "wait")

    def test_drifted_data_recommends_retrain(self):
        r = self.client.post("/evaluate", json=self._payload(self.cur_drift))
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["action"], "retrain")
        self.assertGreater(body["net_benefit"], 0)
        self.assertIn("x", body["drifted_features"])

    def test_freeze_suppresses_retrain(self):
        r = self.client.post(
            "/evaluate", json=self._payload(self.cur_drift, freeze_active=True)
        )
        self.assertEqual(r.json()["action"], "alert")

    def test_empty_feature_map_rejected(self):
        r = self.client.post("/evaluate", json=self._payload({}))
        self.assertEqual(r.status_code, 422)

    def test_invalid_error_rate_rejected(self):
        r = self.client.post(
            "/evaluate", json=self._payload(self.cur_drift, baseline_error_rate=5)
        )
        self.assertEqual(r.status_code, 422)


if __name__ == "__main__":
    unittest.main()
