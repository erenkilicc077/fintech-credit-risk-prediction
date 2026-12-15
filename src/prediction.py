"""Transparent inference for synthetic credit card scenarios."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "credit_risk_model.joblib"
MONTHS = ["Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül"]
STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAID = [f"PAY_AMT{i}" for i in range(1, 7)]
# UI order is oldest first. The original model uses September first.
PRESETS = {
    "Artan bakiye": (120000, [32000, 51000, 48000, 74000, 89000, 103000],
                    [8500, 4200, 7800, 3800, 2600, 0], [0, 0, 0, 0, 0, 1]),
    "Düzenli ödeme": (180000, [18000, 24500, 17500, 32000, 28000, 25500],
                      [20500, 18000, 24500, 17500, 32000, 28000], [-1]*6),
    "Tekrarlayan gecikme": (80000, [36000, 45500, 52100, 63500, 72200, 75300],
                             [3400, 800, 0, 2500, 0, 0], [0, 1, 2, 0, 1, 2]),
}
LABELS = {"CREDIT_UTILIZATION": "Limit kullanım oranı", "AVG_PAYMENT": "Ortalama ödeme",
          "MAX_DELAY": "En uzun gecikme", "DELAY_COUNT": "Gecikmeli ay sayısı",
          "LIMIT_BAL": "Kredi limiti", "SEX_1": "Cinsiyet kodu 1", "SEX_2": "Cinsiyet kodu 2",
          "EDUCATION_1": "Eğitim kodu 1", "AGE": "Yaş"}
for i, month in enumerate(reversed(MONTHS)):
    LABELS[STATUS[i]] = month + " ödeme durumu"
    LABELS[PAID[i]] = month + " ödemesi"
    LABELS[BILLS[i]] = month + " ekstresi"


def features(limit, bills, paid, status, age=35, sex=2, education=2, marriage=2):
    """Rebuild the notebook features without customer ID or target."""
    if not 10000 <= limit <= 1000000 or any(len(a) != 6 for a in [bills, paid, status]):
        raise ValueError("Limit 10.000–1.000.000 NT$ olmalı ve altı ay eksiksiz girilmeli.")
    if not np.isfinite([bills, paid, status]).all() or min(paid) < 0:
        raise ValueError("Tüm alanları doldur. Ödeme tutarı negatif olamaz.")
    if any(v not in range(-2, 9) for v in status):
        raise ValueError("Ödeme durumu −2 ile 8 arasında bir tam sayı olmalı.")
    row = dict(LIMIT_BAL=limit, SEX=sex, EDUCATION=education, MARRIAGE=marriage, AGE=age)
    for names, values in ((STATUS, status), (BILLS, bills), (PAID, paid)):
        row.update(zip(names, reversed(values)))
    row.update(CREDIT_UTILIZATION=bills[-1]/limit, AVG_PAYMENT=np.mean(paid),
               DELAY_COUNT=sum(v > 0 for v in status), MAX_DELAY=max(0, max(status)))
    return pd.DataFrame([row])


class RiskModel:
    def __init__(self):
        # Only load the trusted local artifact produced by the project notebook.
        self.pipe = joblib.load(MODEL)
        self.forest = self.pipe["classifier"]
        self.names = [s.split("__", 1)[-1] for s in self.pipe[:-1].get_feature_names_out()]
        self.positive = list(self.forest.classes_).index(1)
        self.explainer = shap.TreeExplainer(self.forest)

    def explain(self, frame):
        frame = frame.loc[:, self.pipe.feature_names_in_]
        transformed = self.pipe[:-1].transform(frame)
        prob = float(self.pipe.predict_proba(frame)[0, self.positive])
        base = float(self.explainer.expected_value[self.positive])
        values = self.explainer.shap_values(transformed)[0, :, self.positive]
        if len(values) != len(self.names) or not np.isclose(base + values.sum(), prob, atol=1e-5):
            raise ValueError("SHAP katkıları model çıktısıyla eşleşmedi.")
        ranked = sorted(zip(self.names, values.tolist()), key=lambda pair: -abs(pair[1]))
        return prob, base, ranked

