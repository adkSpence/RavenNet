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
        # print("Shape of train_feats_intercepts:", train_feats_intercepts.shape)

        return self

    def predict(self, test_feats: np.ndarray):
        # Prepare the input features matrix, matching the model structure as well
        test_feats_intercept = np.c_[np.ones((test_feats.shape[0], 1)), test_feats]
        # Predict using the learned weights
        return test_feats_intercept @ self.weights


class SGDRegression(BaseRegressor):
    def __init__(self, eta=0.01, n_iterations=1000, batch_size=1, bias=True):
        self.eta = eta
        self.n_iterations = n_iterations
        self.batch_size = batch_size
        self.bias = bias
        self.weights_ = None

    def fit(self, input_feats, targets):
        n_samples, n_features = input_feats.shape
        # Initializing weights
        self.weights_ = np.random.randn(n_features + (1 if self.bias else 0))
        # Add bias term if necessary
        if self.bias:
            input_feats = np.c_[np.ones((n_samples, 1)), input_feats]

        for _ in range(self.n_iterations):
            for i in range(0, n_samples, self.batch_size):
                end_i = i + self.batch_size
                input_ith_term = input_feats[i:end_i]
                target_ith_term = input_feats[i:end_i]
                output = input_ith_term.dot(self.weights_)
                errors = output - target_ith_term
                gradients = input_ith_term.T.dot(errors) / self.batch_size
                self.weights_ -= self.eta * gradients

        return self

    def predict(self, input_feats):
        if self.bias:
            input_feats = np.c_[np.ones((input_feats.shape[0], 1)), input_feats]
        return input_feats.dot(self.weights_)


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
