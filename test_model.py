
import pandas as pd
import joblib
import numpy as np
import os

print("=" * 45)
print("       CREDIGUIDE AI - MODEL TESTING")
print("=" * 45)

# Check required files
assert os.path.exists("dataset/credit_data.csv"), "Dataset missing!"
assert os.path.exists("model/credit_model.pkl"), "Model missing!"

print("\n[PASS] Dataset and model files found.")

# Load dataset and model
df = pd.read_csv("dataset/credit_data.csv")
model = joblib.load("model/credit_model.pkl")

# Check dataset
required_columns = [
    "monthly_income",
    "monthly_debt",
    "credit_utilization",
    "late_payments",
    "previous_defaults",
    "creditworthy"
]

assert list(df.columns) == required_columns
assert not df.isnull().values.any()
assert len(df) == 1000

print("[PASS] Dataset structure verified.")
print("[PASS] No missing values found.")

# Prepare test cases
test_cases = pd.DataFrame([
    {
        "monthly_income": 80000,
        "monthly_debt": 5000,
        "credit_utilization": 15,
        "late_payments": 0,
        "previous_defaults": 0
    },
    {
        "monthly_income": 15000,
        "monthly_debt": 35000,
        "credit_utilization": 90,
        "late_payments": 6,
        "previous_defaults": 2
    },
    {
        "monthly_income": 45000,
        "monthly_debt": 15000,
        "credit_utilization": 40,
        "late_payments": 1,
        "previous_defaults": 0
    }
])

# Test predictions
predictions = model.predict(test_cases)
probabilities = model.predict_proba(test_cases)

assert len(predictions) == 3
assert set(predictions).issubset({0, 1})
assert probabilities.shape == (3, 2)
assert np.isfinite(probabilities).all()
assert np.allclose(probabilities.sum(axis=1), 1)

print("[PASS] Prediction tests completed.")
print("[PASS] Probability validation completed.")

# Test repeatability
first_prediction = model.predict(test_cases)
second_prediction = model.predict(test_cases)

assert np.array_equal(first_prediction, second_prediction)

print("[PASS] Repeatability test completed.")

# Display results
print("\n========== TEST RESULTS ==========")

for i, prediction in enumerate(predictions):

    result = "GOOD" if prediction == 1 else "POOR"

    print(f"\nTest Case {i + 1}")
    print("Prediction:", result)
    print("Model Confidence:",
          round(max(probabilities[i]) * 100, 2), "%")

print("\nALL TESTS COMPLETED SUCCESSFULLY!")
print("=" * 45)
