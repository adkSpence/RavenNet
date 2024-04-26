import numpy as np

from src.base import BaseRegressor, BaseClassifier


class LinearRegressor(BaseRegressor):
    def __init__(self):
        self.weights = None

    def fit(self, train_feats: np.ndarray, train_targets: np.ndarray):
        # Add a column of ones to train_feats to find the intercept
        train_feats_intercepts = np.c_[np.ones((train_feats.shape[0], 1)), train_feats]
        # Compute the weights using the Normal Equation
        self.weights = np.linalg.inv(train_feats_intercepts.T @ train_feats_intercepts) @ train_feats_intercepts.T @ train_targets
        return self

    def predict(self, input_feats: np.ndarray):
        # Prepare the input features matrix, matching the model structure as well
        X_b = np.c_[np.ones((input_feats.shape[0], 1)), input_feats]
        # Predict using the learned weights
        return X_b @ self.weights


class SGDRegression(BaseRegressor):
    def __init__(self, eta: float = 0.001, n_iterations: int = 1000, batch_size: int = 1, bias: bool = False):
        super(SGDRegression).__init__()
        self.bias_ = None
        self.weights_ = None
        self.eta = eta
        self.n_iterations = n_iterations
        self.batch_size = batch_size
        self.bias = bias


class LogisticRegression(BaseClassifier):
    """
    Logistic Regression.
    """

    def __init__(self, lr: float = 1e-3, epochs: int = 100):
        self.lr = lr
        self.epochs = epochs
        self.w_ = np.array([])
        self.w_history_ = np.array([])
        self.w_0_ = 0
