# =========================================================
# INFERENCE + LATENCY TESTING
# =========================================================

import joblib
import time
import numpy as np

# =========================================================
# LOAD MODEL
# =========================================================

model = joblib.load("wine_model.pkl")

print("Model loaded successfully!")

# =========================================================
# SAMPLE INPUT
# =========================================================

sample_data = np.array([
    [13.2, 1.78, 2.14, 11.2, 100, 2.65,
     2.76, 0.26, 1.28, 4.38, 1.05,
     3.4, 1050]
])

# =========================================================
# LATENCY MEASUREMENT
# =========================================================

start_time = time.time()

prediction = model.predict(sample_data)

end_time = time.time()

latency = (end_time - start_time) * 1000

# =========================================================
# OUTPUT
# =========================================================

print("\nPrediction:", prediction[0])

print(f"Latency: {latency:.4f} ms")