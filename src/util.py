from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
from pathlib import Path

from pandas import DataFrame


# Make train test compatible with Dataframes/Numpy Arrays
def train_test_split(input_feats: Union[pd.DataFrame, np.ndarray],
                     targets: Union[pd.DataFrame, np.ndarray],
                     test_size: float = 0.2,
                     random_state: Optional[int] = None) -> Tuple[
    Union[pd.DataFrame, np.ndarray], Union[pd.DataFrame, np.ndarray], Union[pd.DataFrame, np.ndarray], Union[
        pd.DataFrame, np.ndarray]]:
    """
    Split data into train and test sets.

    :param input_feats: Input features, can be a pandas DataFrame or a NumPy array.
    :param targets: Targets, can be a pandas DataFrame or a NumPy array.
    :param test_size: Proportion of the dataset to include in the test split.
    :param random_state: Seed used by the random number generator.
    :return: Tuple containing train features, test features, train targets, and test targets.
    """
    rng = np.random.RandomState(random_state)

    if isinstance(input_feats, pd.DataFrame):
        indices = rng.permutation(input_feats.index)
        test_size_count = int(test_size * input_feats.shape[0])
        test_indices, train_indices = indices[:test_size_count], indices[test_size_count:]

        return (input_feats.loc[train_indices], input_feats.loc[test_indices],
                targets.loc[train_indices], targets.loc[test_indices])

    elif isinstance(input_feats, np.ndarray):
        indices = rng.permutation(input_feats.shape[0])
        test_size_count = int(test_size * input_feats.shape[0])
        test_indices, train_indices = indices[:test_size_count], indices[test_size_count:]

        return (input_feats[train_indices], input_feats[test_indices],
                targets[train_indices], targets[test_indices])

    else:
        raise ValueError("input_feats and targets must be either pandas DataFrame or NumPy array.")


# TODO test this
def normalize(input_feats, upper_bound=1):
    input_feats /= np.max(np.abs(input_feats), axis=0)
    input_feats *= (upper_bound / input_feats.max())
    return input_feats


def make_classification(n_samples: int = 2000, random_state: Optional[int] = None) -> tuple[DataFrame, int]:
    rng = np.random.RandomState(random_state)

    # Generate (= sample) artificial algorithm training times
    actual_training_time = rng.uniform(100, 300, n_samples)
    # Add noise to the
    training_time = actual_training_time + rng.normal(0, 10, n_samples)

    actual_power_consumption = rng.normal(1000, actual_training_time)
    power_consumption = actual_power_consumption + rng.normal(0, 50, n_samples)

    actual_probs = normalize(1 + np.sin(actual_training_time + actual_power_consumption))
    cut_probs = np.array(actual_probs > 0.5, dtype=np.int)

    draw_classes = rng.binomial(4, actual_probs)

    data = pd.DataFrame(np.stack([training_time, power_consumption, cut_probs], axis=1),
                        columns=["training_time", "power_consumption", "cut_probs"])
    target = draw_classes
    return data, target


def make_regression(n_samples: int = 2000, random_state: Optional[int] = None) -> Tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.RandomState(random_state)

    performance_intercept = 72
    performance_slope = 4.9
    training_time = rng.uniform(100, 300, n_samples)
    noisy_training_time = training_time + rng.normal(0, 10, n_samples)
    performances = performance_intercept + performance_slope * training_time + rng.normal(0, training_time / 100)

    def _normalize(input_feats, upper_bound=1):
        input_feats /= np.max(np.abs(input_feats), axis=0)
        input_feats *= (upper_bound / input_feats.max())
        return input_feats

    performances = _normalize(performances)
    data = pd.DataFrame([noisy_training_time], columns=["training_time"])
    return data, performances


# ------------------------------------------- Optimizations: Might have to restructure later --------------------------- #
def stochastic_gradient_descent(input_feats: np.ndarray, targets: np.ndarray, epochs=1000, learning_rate=0.01):
    n_observations, n_features = input_feats.shape
    input_intercept = np.c_[np.ones((n_observations, 1)), input_feats]

    weights = np.random.randn(n_features + 1)

    for epoch in range(epochs):
        for i in range(n_observations):
            random_index = np.random.randint(n_observations)
            input_ith_term = input_intercept[random_index: random_index + 1]
            target_ith_term = targets[random_index: random_index + 1]

            prediction = input_ith_term.dot(weights)
            error = prediction - target_ith_term

            gradients = 2 * input_ith_term.T.dot(error)
            weights -= learning_rate * gradients

    return weights


# Util function for traversing directories
def load_data_folders(base_path):
    base_path = Path(base_path)
    data = []
    labels = []
    categories = []

    print(f"Base path: {base_path}")

    # List each directory in the base path
    for category in base_path.iterdir():
        if category.is_dir():
            categories.append(category.name)
            for file_path in category.iterdir():
                if file_path.is_file():
                    try:
                        with file_path.open('r', encoding='latin1') as file:
                            data.append(file.read())
                            labels.append(category.name)
                    except IOError as e:
                        print(f"Error reading file {file_path}: {e}")
    return data, labels, categories


def safe_indexing(input_feats, indices, axis=0):

    if isinstance(input_feats, pd.DataFrame):
        if axis == 0:
            return input_feats.iloc[indices].values
        elif axis == 1:
            return input_feats.iloc[:, indices].values
    elif isinstance(input_feats, pd.Series):
        return input_feats.iloc[indices].values
    elif isinstance(input_feats, np.ndarray):
        if axis == 0:
            return input_feats[indices]
        elif axis == 1:
            return input_feats[:, indices]
    else:
        raise TypeError(f"Input data must be a pandas DataFrame, Series, or a numpy ndarray. Got {type(input_feats)} instead.")
