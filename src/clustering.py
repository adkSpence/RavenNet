from typing import Optional, List, Tuple
import numpy as np
from src.base import BaseEstimator


class KMeans(BaseEstimator):
    def __init__(self, n_clusters: int = 2, max_iter: int = 100, tol: float = 1e-4, random_state: Optional[int] = None):
        """
        KMeans clustering algorithm.

        Args:
            n_clusters (int): The number of clusters to form.
            max_iter (int): Maximum number of iterations of the k-means algorithm.
            tol (float): Relative tolerance in regard to inertia to declare convergence.
            random_state (Optional[int]): Random seed for centroid initialization.
        """
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.rng_ = np.random.RandomState(random_state)
        self.centroids_ = None

    def _initialize_centroids(self, input_feats: np.ndarray):
        """
        Initialize centroids by randomly selecting unique data points.

        Args:
            input_feats (np.ndarray): The input features for clustering.
        """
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
    def _calculate_distance(point: np.ndarray, centroid: np.ndarray) -> float:
        """
        Calculate the Euclidean distance between a point and a centroid.

        Args:
            point (np.ndarray): Observation in dataset.
            centroid (np.ndarray): Center of cluster.

        Returns:
            float: Euclidean distance.
        """
        return np.sqrt(np.sum((point - centroid) ** 2))

    def _assign_clusters(self, input_feats: np.ndarray) -> List[List[np.ndarray]]:
        """
        Assign each observation to the nearest centroid.

        Args:
            input_feats (np.ndarray): The input features for clustering.

        Returns:
            List[List[np.ndarray]]: List of clusters, each containing the points assigned to that cluster.
        """
        clusters = [[] for _ in range(self.n_clusters)]

        for observation in input_feats:
            distances = [self._calculate_distance(observation, centroid) for centroid in self.centroids_]
            cluster_index = np.argmin(distances)
            clusters[cluster_index].append(observation)

        return clusters

    def _update_centroids(self, clusters: List[List[np.ndarray]]):
        """
        Update centroids by calculating the mean of all points in each cluster.

        Args:
            clusters (List[List[np.ndarray]]): List of clusters, each containing the points assigned to that cluster.
        """
        new_centroids = []

        for cluster in clusters:
            if cluster:
                new_centroid = np.mean(cluster, axis=0)
                new_centroids.append(new_centroid)

        self.centroids_ = np.array(new_centroids)

    def _converged(self, old_centroids: np.ndarray) -> bool:
        """
        Check if the algorithm has converged.

        Args:
            old_centroids (np.ndarray): Previous centroids.

        Returns:
            bool: True if the algorithm has converged, False otherwise.
        """
        distances = [self._calculate_distance(old, new) for old, new in zip(old_centroids, self.centroids_)]
        return sum(distances) <= self.tol

    def fit(self, train_feats: np.ndarray, train_targets: Optional[np.ndarray] = None) -> 'KMeans':
        """
        Compute k-means clustering.

        Args:
            train_feats (np.ndarray): Training instances to cluster.
            train_targets (Optional[np.ndarray]): Ignored. Present for API consistency by convention.

        Returns:
            self: Fitted estimator.
        """
        self._initialize_centroids(train_feats)

        for _ in range(self.max_iter):
            old_centroids = np.copy(self.centroids_)
            clusters = self._assign_clusters(train_feats)
            self._update_centroids(clusters)

            if self._converged(old_centroids):
                break

        return self

    def predict(self, input_feats: np.ndarray) -> np.ndarray:
        """
        Predict the closest cluster each sample in input_feats belongs to.

        Args:
            input_feats (np.ndarray): New data to predict.

        Returns:
            np.ndarray: Index of the cluster each sample belongs to.
        """
        predictions = []

        for observation in input_feats:
            distances = [self._calculate_distance(observation, centroid) for centroid in self.centroids_]
            cluster_index = np.argmin(distances)
            predictions.append(cluster_index)

        return np.array(predictions)

    def inertia(self, input_feats: np.ndarray) -> float:
        """
        Calculate the inertia, which is the sum of squared distances of samples to their closest cluster center.

        Args:
            input_feats (np.ndarray): Data to compute the inertia.

        Returns:
            float: Inertia value.
        """
        clusters = self._assign_clusters(input_feats)
        total_inertia = 0

        for i, cluster in enumerate(clusters):
            total_inertia += sum([self._calculate_distance(point, self.centroids_[i]) ** 2 for point in cluster])

        return total_inertia

    def elbow_method(self, input_feats: np.ndarray, k_range: range) -> Tuple[List[int], List[float]]:
        """
        Use the elbow method to find the optimal number of clusters.

        Args:
            input_feats (np.ndarray): Data to cluster.
            k_range (range): Range of k values to try.

        Returns:
            Tuple[List[int], List[float]]: k values and their corresponding inertia values.
        """
        inertia_values = []

        for k in k_range:
            self.n_clusters = k
            self.fit(input_feats)
            inertia_values.append(self.inertia(input_feats))

        return list(k_range), inertia_values