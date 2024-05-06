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
        self.weights = None

    def fit(self, input_feats, targets):
        n_samples, n_features = input_feats.shape
        # Initializing weights
        self.weights = np.random.randn(n_features + (1 if self.bias else 0))
        # Add bias term if necessary
        if self.bias:
            input_feats = np.c_[np.ones((n_samples, 1)), input_feats]

        for _ in range(self.n_iterations):
            for i in range(0, n_samples, self.batch_size):
                end_i = i + self.batch_size
                input_ith_term = input_feats[i:end_i]
                target_ith_term = targets[i:end_i]
                output = input_ith_term.dot(self.weights)
                errors = output - target_ith_term
                gradients = input_ith_term.T.dot(errors) / self.batch_size
                self.weights -= self.eta * gradients

        return self

    def predict(self, input_feats):
        if self.bias:
            input_feats = np.c_[np.ones((input_feats.shape[0], 1)), input_feats]
        return input_feats.dot(self.weights)


class LogisticRegression(BaseClassifier):
    """
    Logistic Regression.
    """

    def __init__(self, lr: float = 1e-3, epochs: int = 100, threshold: float = 0.5):
        self.lr = lr
        self.epochs = epochs
        self.w_ = np.array([])
        self.w_history_ = []
        self.w_0_ = 0
        self.threshold = threshold

    def fit(self, input_feats: np.ndarray, targets: np.ndarray):
        """
        Fit the Logistic Regression model using Gradient Descent
        """

        n_samples, n_features = input_feats.shape
        self.w_ = np.zeros(n_features)

        for epoch in range(self.epochs):
            predictions = self.compute_proba(input_feats)

            # Compute gradients w.r.t the weights
            grad = np.dot(input_feats.T, (predictions - targets)) / n_samples

            # Compute gradients w.r.t to bias
            grad_bias = np.sum(predictions - targets) / n_samples

            # Update weights and bias
            self.w_ -= self.lr * grad
            self.w_0_ -= self.lr * grad_bias

            # Save history for plotting
            if epoch % 10 == 0:
                loss = -np.mean(targets * np.log(predictions) + (1 - targets) * np.log(1 - predictions))
                print(f"Epoch {epoch}, Loss: {loss}, First Gradient: {grad[0]}")

                self.w_history_.append(self.w_.copy())

        self.w_history_ = np.array(self.w_history_)

    @staticmethod
    def sigmoid(z):
        """
        Transform linear output into sigmoid function.
        Args:
            z: Linear combination of input features

        Returns:

        """
        return 1 / (1 + np.exp(-z))

    def compute_proba(self, input_feats):
        """
        Predict probability estimates for given input features.
        Args:
            input_feats: Input features

        Returns: Probability estimates

        """
        z = np.dot(input_feats, self.w_) + self.w_0_
        return self.sigmoid(z)

    def predict(self, input_feats):
        """
        Predict class for given input features.
        Args:
            input_feats: Input features from dataset

        Returns: Predicted class for given input features. (int)

        """

        probability = self.compute_proba(input_feats)
        return (probability >= self.threshold).astype(int)


class MultiClassLogisticRegression(BaseClassifier):

    """
    Multi-class Logistic Regression using the One-vs-Rest approach.
    """
    def __init__(self, lr=1e-3, epochs=100, threshold=0.5):
        self.lr = lr
        self.epochs = epochs
        self.threshold = threshold
        self.classifiers = []
        self.classes_ = None

    def fit(self, input_feats, targets):
        self.classes_ = np.unique(targets)

        for cls in self.classes_:
            # Create a binary target where the current class is positive (1) and all others are negative (0)
            binary_target = (targets == cls).astype(int)

            # Train a logistic regression model for each binary target
            clf = LogisticRegression(lr=self.lr, epochs=self.epochs, threshold=self.threshold)
            clf.fit(input_feats, binary_target)
            self.classifiers.append(clf)

    def predict(self, input_feats):
        # Collect the probability scores from each classifier
        probs = np.array([clf.compute_proba(input_feats) for clf in self.classifiers]).T
        # Select the class with the highest probability for each sample
        return self.classes_[np.argmax(probs, axis=1)]
