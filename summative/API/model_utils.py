"""
Shared model utility classes used both by the training notebook (for saving)
and the FastAPI app (for loading). Keeping this class in its own importable
module ensures joblib/pickle can resolve it consistently on both sides.
"""
import numpy as np


class BGDModel:
    """A minimal linear regression predictor trained via full-batch gradient descent."""

    def __init__(self, weights: np.ndarray, bias: float):
        self.weights = weights
        self.bias = bias

    def predict(self, X):
        X = np.asarray(X)
        return X.dot(self.weights) + self.bias
