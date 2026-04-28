import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, 'artifacts')

class FraudPredictor:
    def __init__(self):
        self.iso_forest   = joblib.load(os.path.join(ARTIFACTS_DIR, 'iso_forest.pkl'))
        self.xgb_model    = joblib.load(os.path.join(ARTIFACTS_DIR, 'xgb_model.pkl'))
        self.meta_learner = joblib.load(os.path.join(ARTIFACTS_DIR, 'meta_learner.pkl'))
        self.scaler       = StandardScaler()
        print("All model artifacts loaded successfully!")

    def predict(self, features: dict) -> dict:
        amount = np.array([[features['amount']]])
        time   = np.array([[features['time']]])

        amount_scaled = self.scaler.fit_transform(amount)[0][0]
        time_scaled   = self.scaler.fit_transform(time)[0][0]

        v_features = [features[f'v{i}'] for i in range(1, 29)]
        feature_vector = np.array(v_features + [amount_scaled, time_scaled]).reshape(1, -1)

        iso_score    = self.iso_forest.decision_function(feature_vector)[0]
        xgb_prob     = self.xgb_model.predict_proba(feature_vector)[0][1]

        stacked      = np.column_stack([[iso_score], [xgb_prob]])
        final_prob   = self.meta_learner.predict_proba(stacked)[0][1]
        is_fraud     = bool(final_prob >= 0.5)

        return {
            "is_fraud":          is_fraud,
            "fraud_probability": round(float(final_prob), 4),
            "iso_score":         round(float(iso_score), 4),
            "xgb_probability":   round(float(xgb_prob), 4)
        }

predictor = FraudPredictor()