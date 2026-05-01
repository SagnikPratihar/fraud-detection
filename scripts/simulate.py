import pandas as pd
import numpy as np
import requests
import time
import random

API_URL = "http://localhost:8000/api/v1/predict"
DATA_PATH = "../data/creditcard.csv"
NUM_TRANSACTIONS = 100  
SLEEP_BETWEEN = 0.5     

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

# Get a mix — 80 legitimate, 20 fraud
legit = df[df['Class'] == 0].sample(80, random_state=42)
fraud = df[df['Class'] == 1].sample(20, random_state=42)
sample = pd.concat([legit, fraud]).sample(frac=1, random_state=42)  # shuffle

print(f"Sending {len(sample)} transactions to API...\n")

fraud_caught = 0
total_fraud  = 0

for i, (_, row) in enumerate(sample.iterrows()):
    payload = {
        "time":   row['Time'],
        "amount": row['Amount'],
        **{f"v{j}": row[f'V{j}'] for j in range(1, 29)}
    }

    try:
        response = requests.post(API_URL, json=payload, timeout=5)
        result   = response.json()

        actual_fraud    = int(row['Class'])
        predicted_fraud = int(result['is_fraud'])

        if actual_fraud == 1:
            total_fraud += 1
            if predicted_fraud == 1:
                fraud_caught += 1

        status = "🚨 FRAUD" if result['is_fraud'] else "✅ OK"
        print(
            f"[{i+1:3d}] {status} | "
            f"Amount: €{row['Amount']:8.2f} | "
            f"Prob: {result['fraud_probability']:.4f} | "
            f"Velocity: {result['velocity_score']}"
        )

    except Exception as e:
        print(f"[{i+1:3d}] ERROR — {e}")

    time.sleep(SLEEP_BETWEEN)

print(f"\n=== Simulation Complete ===")
print(f"Fraud caught: {fraud_caught}/{total_fraud} ({fraud_caught/total_fraud*100:.1f}% recall)")