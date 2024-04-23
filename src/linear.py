import numpy as np

from base import BaseRegressor, BaseClassifier


class LinearRegressor(BaseRegressor):
    def __init__(self):
        self.weights_ = None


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
