"""
Module for SVM classifier (Session 08).

"""
from src.base import BaseClassifier
import numpy as np


class SVC(BaseClassifier):
    """
    Support Vector Classifier (SVC) implementation.

    Parameters:
    lr : float, optional (default=1.0)
        Learning rate for weight updates.
    tol : float, optional (default=1e-4)
        Tolerance for stopping criteria.
    max_iter : int, optional (default=1000)
        Maximum number of iterations.
    kernel : str, optional (default='linear')
        Type of kernel to be used. Currently only has 'linear' kernel implementation
    """

    def __init__(self, lr: float = 1.0, tol: float = 1e-4, max_iter: int = 1000, kernel: str = 'linear'):
        self.lr = lr
        self.tol = tol
        self.max_iter = max_iter
        self.kernel = kernel
        self.weights = None
        self.bias = None

    @staticmethod
    def linear_kernel(vec1, vec2):
        """
        Compute the linear kernel between two vectors.

        Parameters:
        vec1 : array-like
            First vector.
        vec2 : array-like
            Second vector.

        Returns:
        float
            Dot product of the two vectors.
        """
        return np.dot(vec1, vec2.T)

    def fit(self, features, labels):
        """
        Fit the SVC model according to the given training data.

        Parameters:
        features : array-like, shape (n_samples, n_features)
            Training data.
        labels : array-like, shape (n_samples,)
            Target values (class labels).
        """
        n_samples, n_features = features.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for epoch in range(self.max_iter):
            for idx, sample in enumerate(features):
                # Ensure sample and weights are numeric
                try:
                    sample = np.array(sample, dtype=float)
                except ValueError as e:
                    print(f"Error converting sample to float at index {idx}: {sample}")
                    raise e

                try:
                    self.weights = np.array(self.weights, dtype=float)
                    labels = np.array(labels, dtype=float)

                    # Condition for updating weights and bias
                    condition = labels[idx] * (np.dot(sample, self.weights) - self.bias) >= 1
                    if condition:
                        self.weights -= self.lr * (2 * 1 / self.max_iter * self.weights)
                    else:
                        self.weights -= self.lr * (2 * 1 / self.max_iter * self.weights - np.dot(sample, labels[idx]))
                        self.bias -= self.lr * labels[idx]
                except ValueError as e:
                    print(f"Error in computation at index {idx} during epoch {epoch}: {sample}")
                    raise e

            # Print weights and bias for every 100th epoch
            if epoch % 100 == 0:
                print(f'Epoch {epoch}: weights={self.weights}, bias={self.bias}')

    def predict(self, input_feats):
        """
        Perform classification on samples in input_feats.

        Parameters:
        input_feats : array-like, shape (n_samples, n_features)
            Samples to predict.

        Returns:
        array, shape (n_samples,)
            Predicted class labels for each sample.
        """
        approximation = np.dot(input_feats, self.weights) - self.bias
        return np.sign(approximation)


class SVR(SVC):
    """
    Support Vector Regressor (SVR) implementation, inheriting from SVC.

    Parameters:
    lr : float, optional (default=1.0)
        Learning rate for weight updates.
    tol : float, optional (default=1e-4)
        Tolerance for stopping criteria.
    max_iter : int, optional (default=1000)
        Maximum number of iterations.
    kernel : str, optional (default='linear')
        Type of kernel to be used. Only 'linear' is supported in this implementation.
    """

    def __init__(self, lr: float = 1.0, tol: float = 1e-4, max_iter: int = 1000, kernel: str = 'linear'):
        super().__init__(lr=lr, tol=tol, max_iter=max_iter, kernel=kernel)
