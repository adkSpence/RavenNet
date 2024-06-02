from typing import Optional

import numpy as np

from base import BaseEstimator


class KMeans(BaseEstimator):
    def __init__(self, n_clusters: int = 2, max_iter: int = 100, tol: float = 1e-4, random_state: Optional[int] = None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.rng_ = np.random.RandomState(random_state)
        self.centroids_ = None

    def _initialize_centroids(self, input_feats):
        num_samples = len(input_feats)
        unique_points = set(tuple(observation) for observation in input_feats)

        if len(unique_points) < self.n_clusters:
            raise ValueError("Not enough unique points to initialize centroids")

        unique_centroids = []

        while len(unique_centroids) < self.n_clusters:
            new_sample_obs_idx = self.rng_.choice(num_samples, self.n_clusters - len(unique_centroids), replace=False)
            new_centroids = [tuple(input_feats[idx]) for idx in new_sample_obs_idx]
            unique_centroids.extend(new_centroid for new_centroid in new_centroids if new_centroid not in unique_centroids)

        self.centroids_ = np.array(unique_centroids[: self.n_clusters])

    @staticmethod
    def _calculate_distance(point, centroid):
        """
        Calculate the distance (Euclidian) between a point and a centroid.
        Args:
            point: Observation in dataset
            centroid: "Center of cluster"

        Returns: Euclidian distance

        """
        return np.sqrt(np.sum((point - centroid) ** 2))

    def _assign_clusters(self, input_feats):
        clusters = [[] for _ in range(self.n_clusters)]

        for observation in input_feats:
            distances = [self._calculate_distance(observation, centroid) for centroid in self.centroids_]
            cluster_index = np.argmin(distances)
            clusters[cluster_index].append(observation)

        return clusters

    def _update_centroids(self, clusters):
        new_centroids = []
        valid_clusters = 0

        for cluster in clusters:
            if cluster:
                new_centroid = np.mean(cluster, axis=0)
                new_centroids.append(new_centroid)
                valid_clusters += 1

        self.n_clusters = valid_clusters
        self.centroids_ = np.array(new_centroids)

    def _converged(self, old_centroids):
        distances = [self._calculate_distance(old, new) for old, new in zip(old_centroids, self.centroids_)]

        return sum(distances) <= self.tol

    def fit(self, train_feats, train_targets=None):
        """

        Args:
            train_feats:
            train_targets: Set to None -> No known labels for Unsupervised Learning
                            Present here to match signature in BaseEstimator fit method.
        """
        self._initialize_centroids(train_feats)

        for _ in range(self.max_iter):
            old_centroids = np.copy(self.centroids_)
            clusters = self._assign_clusters(train_feats)
            self._update_centroids(clusters)

            if self._converged(old_centroids):
                break

        return self

    def predict(self, input_feats):
        predictions = []

        for observation in input_feats:
            distances = [self._calculate_distance(observation, centroid) for centroid in self.centroids_]
            cluster_index = np.argmin(distances)
            predictions.append(cluster_index)

        return np.array(predictions)
