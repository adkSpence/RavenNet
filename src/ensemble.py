import numpy as np
import pandas as pd
from src.base import BaseClassifier
from src.tree import DecisionTree  # Import the DecisionTree from previous session (Optional)
from src.util import safe_indexing


class RandomForestClassifier(BaseClassifier):
    """
    RandomForestClassifier is an ensemble learning method that constructs multiple decision trees
    during training and outputs the mode of the classes as the prediction.
    """

    def __init__(self, n_estimators=100, max_depth=None, max_features='sqrt', random_state=None):
        """
        Initialize the RandomForestClassifier.

        :param n_estimators: The number of trees in the forest.
        :param max_depth: The maximum depth of the tree.
        :param max_features: The number of features to consider when looking for the best split.
        :param random_state: Seed used by the random number generator.
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.random_state = np.random.RandomState(random_state)
        self.estimators_ = []

    def _bootstrap_sample(self, input_feats, targets):
        """
        Create a bootstrap sample of the data.

        :param input_feats: Feature matrix.
        :param targets: Target values.
        :return: Bootstrap sample of input features and targets.
        """
        n_samples = input_feats.shape[0]
        indices = self.random_state.randint(0, n_samples, n_samples)
        if np.max(indices) >= n_samples or np.min(indices) < 0:
            raise ValueError(f"Generated indices out of bounds: {indices}")

        input_feats_sample = safe_indexing(input_feats, indices, axis=0)
        targets_sample = safe_indexing(targets, indices, axis=0)

        return input_feats_sample, targets_sample

    def _select_features(self, input_feats):
        """
        Select a subset of features.

        :param input_feats: Feature matrix.
        :return: Indices of selected features.
        """
        n_features = input_feats.shape[1]
        if self.max_features == 'sqrt':
            max_features = int(np.sqrt(n_features))
        elif self.max_features == 'log2':
            max_features = int(np.log2(n_features))
        else:
            max_features = n_features
        features = self.random_state.choice(n_features, max_features, replace=False)
        if np.max(features) >= n_features or np.min(features) < 0:
            raise ValueError(f"Selected features out of bounds: {features}")

        return features

    def fit(self, input_feats, targets):
        """
        Fit the RandomForestClassifier model.

        :param input_feats: Feature matrix.
        :param targets: Target values.
        """
        if not isinstance(input_feats, (pd.DataFrame, np.ndarray)):
            raise TypeError(f"input_feats must be a pandas DataFrame or numpy ndarray, got {type(input_feats)}")
        if not isinstance(targets, (pd.Series, np.ndarray)):
            raise TypeError(f"targets must be a pandas Series or numpy ndarray, got {type(targets)}")

        self.estimators_ = []
        for i in range(self.n_estimators):
            try:
                input_feats_sample, targets_sample = self._bootstrap_sample(input_feats, targets)
                features = self._select_features(input_feats_sample)
                selected_input_feats_sample = safe_indexing(input_feats_sample, features, axis=1)
                tree = DecisionTree(max_depth=self.max_depth)
                tree.fit(selected_input_feats_sample, targets_sample)
                self.estimators_.append((tree, features))
            except Exception as e:
                raise e

    def predict(self, input_feats):
        """
        Predict class labels for samples in input_feats.

        :param input_feats: Feature matrix.
        :return: Predicted class labels.
        """
        if not isinstance(input_feats, (pd.DataFrame, np.ndarray)):
            raise TypeError(f"input_feats must be a pandas DataFrame or numpy ndarray, got {type(input_feats)}")
        predictions = np.zeros((input_feats.shape[0], self.n_estimators))
        for i, (tree, features) in enumerate(self.estimators_):
            if np.max(features) >= input_feats.shape[1] or np.min(features) < 0:
                raise ValueError(f"Prediction features out of bounds: {features}")

            selected_input_feats = safe_indexing(input_feats, features, axis=1)
            predictions[:, i] = tree.predict(selected_input_feats)
        return np.apply_along_axis(lambda x: np.bincount(x.astype(int)).argmax(), axis=1, arr=predictions)


class GradientBoostingClassifier(BaseClassifier):
    """
    GradientBoostingClassifier builds an additive model in a forward stage-wise manner;
    it allows for the optimization of arbitrary differentiable loss functions.
    """

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, random_state=None):
        """
        Initialize the GradientBoostingClassifier.

        :param n_estimators: The number of boosting stages to be run.
        :param learning_rate: Learning rate shrinks the contribution of each tree.
        :param max_depth: The maximum depth of the individual regression estimators.
        :param random_state: Seed used by the random number generator.
        """
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = np.random.RandomState(random_state)
        self.estimators_ = []
        self.init_pred = None

    def fit(self, input_feats, targets):
        """
        Fit the GradientBoostingClassifier model.

        :param input_feats: Feature matrix.
        :param targets: Target values.
        """
        # Convert input_feats and targets to numpy arrays
        input_feats = np.array(input_feats)
        targets = np.array(targets)

        self.estimators_ = []
        self.init_pred = np.mean(targets)
        pred = np.full(targets.shape, self.init_pred)

        for i in range(self.n_estimators):
            residuals = targets - pred

            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(input_feats, residuals)
            update = np.array(tree.predict(input_feats))
            pred += self.learning_rate * update
            self.estimators_.append(tree)

    def predict(self, input_feats):
        """
        Predict class labels for samples in input_feats.

        :param input_feats: Feature matrix.
        :return: Predicted class labels.
        """
        # Convert input_feats to numpy array
        input_feats = np.array(input_feats)

        pred = np.full(input_feats.shape[0], self.init_pred)
        for i, tree in enumerate(self.estimators_):
            update = np.array(tree.predict(input_feats))
            pred += self.learning_rate * update
        return np.round(pred)
