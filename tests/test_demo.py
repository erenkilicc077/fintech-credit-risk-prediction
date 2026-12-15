import unittest
from src.prediction import MODEL, PRESETS, RiskModel, features
from streamlit.testing.v1 import AppTest


class DemoTests(unittest.TestCase):
    def test_inputs(self):
        row = features(*PRESETS["Artan bakiye"]).iloc[0]
        self.assertEqual(len(row), 27)
        self.assertEqual(row.PAY_0, 1)
        self.assertEqual(row.BILL_AMT6, 32000)
        self.assertAlmostEqual(row.CREDIT_UTILIZATION, 103000/120000)
        self.assertAlmostEqual(row.AVG_PAYMENT, 26900/6)
        self.assertEqual(row.MAX_DELAY, 1)
        self.assertEqual(row.DELAY_COUNT, 1)

    def test_invalid(self):
        for limit, status in [(0,0),(10000,9)]:
            with self.assertRaises(ValueError):
                features(limit,[0]*6,[1]*6,[status]*6)

    @unittest.skipUnless(MODEL.exists(), "Train notebook pipeline first")
    def test_model(self):
        model = RiskModel()
        for preset in PRESETS.values():
            score, base, ranked = model.explain(features(*preset))
            self.assertEqual(len(ranked), 20)
            self.assertAlmostEqual(base + sum(v for k,v in ranked), score, places=5)

    @unittest.skipUnless(MODEL.exists(), "Train notebook pipeline first")
    def test_panel(self):
        app = AppTest.from_file("../app.py", default_timeout=60).run()
        self.assertFalse(app.exception)
        before = app.text[0].value
        app.selectbox[0].select("Tekrarlayan gecikme").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertNotEqual(before,app.text[0].value)
