from abc import abstractmethod
import numpy as np


class BaseEstimator:
    @abstractmethod
    def fit(self, train_feats: np.ndarray, train_targets: np.ndarray):
        """
        Fit the estimator to the training data.

        Parameters:
        train_feats (np.ndarray): Training features, shape (N, d) -> N: observations, d: attributes
        train_targets (np.ndarray): Training target values, shape (N, 1) -> N: observations, 1: targets

        Returns:
        None
        """
        raise NotImplementedError("Subclasses must implement this method.")


class BaseTransformer(BaseEstimator):
    @abstractmethod
    def transform(self, train_feats: np.array) -> np.array:
        """
        :param train_feats: numpy array of shape (N, d) with N being the number of samples and d being the number of feature dimensions
        :return: numpy array of shape (N, d) with N being the number of samples and d being the number of feature dimensions after transformation
        """
        raise NotImplementedError


class BaseClassifier(BaseEstimator):
    @abstractmethod
    def predict(self, input_feats: np.ndarray) -> np.ndarray:
        """
        :param input_feats: np array of shape (N, d)
        :return:
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def score(self, train_feats: np.ndarray, train_targets: np.ndarray) -> float:
        """
        :param train_feats: numpy array of shape (N, d) with N being the number of samples and d being the number of feature dimensions
        :param train_targets: numpy array of shape (N, 1) with N being the number of samples as in the provided features and 1 being the number of target dimensions
        :return: accuracy
        """
        predictions = self.predict(train_feats)
        return float(np.mean(predictions == train_targets))


class BaseRegressor(BaseEstimator):
    @abstractmethod
    def predict(self, input_feats: np.ndarray) -> np.ndarray:
        """
        Predict target values using the trained model.

        Parameters:
        input_feats (np.ndarray): Input features, shape (N, d)

        Returns:
        np.ndarray: Predicted values, shape (N, 1)
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def score(self, test_feats: np.ndarray, test_targets: np.ndarray, method='r_squared') -> float:
        """
        Measures model performance by calculating the R-squared score

        Parameters:
        test_feats (np.ndarray): Input features of Testing Data, shape (N, d)
        test_targets (np.ndarray): True target values, shape (N, 1)

        Returns:
        float: The R-squared score.
        """
        scoring = 0.0
        input_predictions = self.predict(test_feats)

        if method == 'r_squared':
            ss_residuals = np.sum((test_targets - input_predictions) ** 2)     # Quantifies the variance in the dependent variable
            ss_totals = np.sum((test_targets - np.mean(test_targets)) ** 2)   # Used to normalize the residual variance in the calculation of R-squared
            scoring = 1 - (ss_residuals / ss_totals)

        elif method == 'mse':
            scoring = np.mean((test_targets - input_predictions) ** 2)

        return scoring
