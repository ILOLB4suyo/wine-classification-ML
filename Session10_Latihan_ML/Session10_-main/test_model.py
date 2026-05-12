# =========================================================
# PYTEST UNIT TESTING
# =========================================================

import pytest
import joblib
import numpy as np

# =========================================================
# FIXTURE
# Load model once
# =========================================================

@pytest.fixture
def model():
    return joblib.load("wine_model.pkl")


# =========================================================
# TEST 1
# Check model loaded
# =========================================================

def test_model_loaded(model):
    assert model is not None


# =========================================================
# TEST 2
# Check prediction shape
# =========================================================

def test_prediction_shape(model):

    sample_data = np.array([
        [13.2, 1.78, 2.14, 11.2, 100, 2.65,
         2.76, 0.26, 1.28, 4.38, 1.05,
         3.4, 1050]
    ])

    prediction = model.predict(sample_data)

    assert len(prediction) == 1



# =========================================================
# TEST 4
# Probabilities sum to 1
# =========================================================

def test_probability_sum(model):

    sample_data = np.array([
        [13.2, 1.78, 2.14, 11.2, 100, 2.65,
         2.76, 0.26, 1.28, 4.38, 1.05,
         3.4, 1050]
    ])

    probabilities = model.predict_proba(sample_data)

    total_prob = probabilities[0].sum()

    assert total_prob == pytest.approx(1.0, abs=1e-6)


# =========================================================
# TEST 5
# Parameterized Testing
# =========================================================

@pytest.mark.parametrize(
    "sample_data",
    [
        [[13.2, 1.78, 2.14, 11.2, 100, 2.65,
          2.76, 0.26, 1.28, 4.38, 1.05,
          3.4, 1050]],

        [[12.37, 1.17, 1.92, 19.6, 78, 2.11,
          2.0, 0.27, 1.04, 4.68, 1.12,
          3.48, 510]]
    ]
)

def test_multiple_predictions(model, sample_data, expected_class):

    prediction = model.predict(sample_data)

    assert prediction[0] in [0, 1, 2]