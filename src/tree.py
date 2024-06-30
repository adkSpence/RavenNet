from typing import Optional
import numpy as np
from collections import Counter

from src.base import BaseClassifier


class Node:

    def __init__(self, feature=None, threshold=None, data_left=None, data_right=None, gain=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.data_left = data_left
        self.data_right = data_right
        self.gain = gain
        self.value = value


class DecisionTree(BaseClassifier):
    """
    Class for decision tree using the ID3 algorithm.
    """

    def __init__(self, criterion: str = 'entropy', random_state: Optional[int] = None, min_samples_split=3,
                 max_depth=2):
        self.criterion = criterion
        self.rng_ = np.random.RandomState(random_state)
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.root = None

    @staticmethod
    def _entropy(s):
        """
        Helper function, calculates entropy from an array of integer values.

        :param s: list
        :return: float, entropy value
        """
        # Convert to integers to avoid runtime errors
        counts = Counter(s)
        # Probabilities of each class label
        probabilities = [count / len(s) for count in counts.values()]

        # Calculate entropy
        entropy_ = -np.sum([p * np.log2(p) for p in probabilities if p > 0])
        return entropy_

    def _information_gain(self, parent, left_child, right_child):
        """
        Helper function, calculates information gain from a parent and two child nodes.

        :param parent: list, the parent node
        :param left_child: list, left child of a parent
        :param right_child: list, right child of a parent
        :return: float, information gain
        """
        num_left = len(left_child) / len(parent)
        num_right = len(right_child) / len(parent)
        return self._entropy(parent) - (num_left * self._entropy(left_child) + num_right * self._entropy(right_child))

    def _best_split(self, input_feats, y):
        """
        Helper function, calculates the best split for given features and target

        :param input_feats: np array, features
        :param y: np array or list, target
        :return: dict
        """
        best_split = {}
        best_info_gain = -1
        n_rows, n_cols = input_feats.shape

        for attribute_idx in range(n_cols):
            curr_feat_col = input_feats[:, attribute_idx]
            for threshold in np.unique(curr_feat_col):
                left_mask = curr_feat_col <= threshold
                right_mask = curr_feat_col > threshold

                df_left = input_feats[left_mask]
                df_right = input_feats[right_mask]
                y_left = y[left_mask]
                y_right = y[right_mask]

                if len(df_left) > 0 and len(df_right) > 0:
                    gain = self._information_gain(y, y_left, y_right)
                    if gain > best_info_gain:
                        best_split = {
                            'feature_index': attribute_idx,
                            'threshold': threshold,
                            'df_left': df_left,
                            'df_right': df_right,
                            'y_left': y_left,
                            'y_right': y_right,
                            'gain': gain
                        }
                        best_info_gain = gain

        return best_split

    def _build(self, input_feats, y, depth=0):
        """
        Helper recursive function, used to build a decision tree from the input data.

        :param input_feats: np array, features
        :param y: np array or list, target
        :param depth: current depth of a tree, used as a stopping criteria
        :return: Node
        """
        n_rows, n_cols = input_feats.shape

        if n_rows >= self.min_samples_split and depth <= self.max_depth:
            best = self._best_split(input_feats, y)

            if 'gain' in best and best['gain'] > 0:
                left = self._build(best['df_left'], best['y_left'], depth + 1)
                right = self._build(best['df_right'], best['y_right'], depth + 1)
                return Node(
                    feature=best['feature_index'],
                    threshold=best['threshold'],
                    data_left=left,
                    data_right=right,
                    gain=best['gain']
                )

        return Node(value=Counter(y).most_common(1)[0][0])

    def fit(self, input_feats, y):
        self.root = self._build(np.array(input_feats), np.array(y))

    def _predict(self, x, tree):
        if tree.value is not None:
            return tree.value
        feature_value = x[tree.feature]
        if feature_value <= tree.threshold:
            return self._predict(x=x, tree=tree.data_left)
        return self._predict(x=x, tree=tree.data_right)

    def predict(self, input_feats):
        return [self._predict(x, self.root) for x in np.array(input_feats)]
