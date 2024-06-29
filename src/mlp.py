"""
Module for the Multi-Layer Perceptron (MLP) regressor (Session 10).

"""
from collections.abc import Sequence
from typing import Optional

import numpy as np

from src.base import BaseRegressor, BaseClassifier


class ModularLinearLayer:
    """
    Modular linear layer of a neural network with L2 regularization term and bias.
    This layer has its own backward and update function, which are needed for use in a modular MLP.

    Attributes:
        in_features: Number of input features
        out_features: Number of output features
        weight_: Weight matrix of shape (in_features, out_features)
        bias_: Bias vector of shape (out_features,)
        _weight_grad: Gradient of the weight matrix
        _bias_grad: Gradient of the bias vector
        _prev_input: Input to the layer, used for backpropagation
    """

    def __init__(self, in_features: int, out_features: int, rng: np.random.RandomState = np.random.RandomState()):
        self._bias_grad = None
        self._weight_grad = None
        self.in_features = in_features
        self.out_features = out_features
        scale = np.sqrt(6.0 / (in_features + out_features))
        self.weight_ = rng.uniform(-scale, scale, size=(in_features, out_features))
        self.bias_ = rng.uniform(-scale, scale, out_features)
        self._prev_input = None

    def __call__(self, input_feats: np.array) -> np.array:
        """
        Forward pass of the layer
        Parameters
        ----------
        input_feats : np array
            Input to the layer of shape (batch_size, in_features)

        Returns
        -------
        np array
            Output of the layer of shape (batch_size, out_features)

        """
        self._prev_input = input_feats  # Store the input to the layer
        output = input_feats.dot(self.weight_) + self.bias_

        print(f'Forward Pass: Output Shape: {output.shape}, Output: {output[:5]}')  # Debug statement

        return output

    def backward(self, upstream_grad: np.ndarray, alpha: Optional[float] = None) -> np.ndarray:
        """
        Backward pass of the layer - only needed for Modular MLPs.
        Parameters
        ----------
        upstream_grad : np.ndarray
            Gradient of the loss w.r.t. the output of the layer
        alpha : Optional[float]
            Regularization parameter

        Returns
        -------
        np.ndarray
            Gradient of the loss w.r.t. the input of the layer

        """
        # TODO Implement backward pass
        print(f'Backward Pass: Upstream Grad Shape: {upstream_grad.shape}')
        print(f'Backward Pass: Prev Input Shape: {self._prev_input.shape}')

        self._weight_grad = self._prev_input.T.dot(upstream_grad) + (alpha * self.weight_ if alpha else 0)
        self._bias_grad = upstream_grad.sum(axis=0)

        print(f'Backward Pass: Weight Grad Shape: {self._weight_grad.shape}')
        print(f'Backward Pass: Bias Grad Shape: {self._bias_grad.shape}')

        # Clip gradients to avoid NaNs
        self._weight_grad = np.clip(self._weight_grad, -1e10, 1e10)
        self._bias_grad = np.clip(self._bias_grad, -1e10, 1e10)

        # Gradient of the loss w.r.t. the input to this layer
        backprop_grad = upstream_grad.dot(self.weight_.T)
        backprop_grad = np.clip(backprop_grad, -1e10, 1e10)

        print(f'Backward Pass: Backprop Grad Shape: {backprop_grad.shape}, Backprop Grad: {backprop_grad[:5]}')  # Debugging print
        return backprop_grad
        # derivative of Cost w.r.t weight

        # Add regularization terms for weights

        # derivative of Cost w.r.t bias, sum across rows

        # derivative of Cost w.r.t _prev_input

    def update(self, lr: float) -> None:
        """
        Update the parameters of the layer - only needed for Modular MLPs.

        Parameters
        ----------
        lr : float
            Learning rate for the update
        """
        self.weight_ -= lr * self._weight_grad
        self.bias_ -= lr * self._bias_grad


class TanhLayer:
    """
    Layer for tanh activation function.
    """

    def __init__(self):
        self._prev_result = None

    def __call__(self, input_feats: np.array) -> np.array:
        self._prev_result = np.tanh(input_feats)
        print(f'Tanh Activation: Output Shape: {self._prev_result.shape}, Output: {self._prev_result[:5]}')  # Debugging print
        return self._prev_result

    def backward(self, upstream_grad):
        """
        Compute the gradient of the ReLU activation function.

        Parameters
        ----------
        upstream_grad : np.ndarray
            The gradient of the cost function w.r.t. the output of the ReLU layer.

        Returns
        -------
        np.ndarray
            The gradient of the cost function w.r.t. the input of the ReLU layer.

        """
        # TODO Implement backward pass
        return upstream_grad * (1 - self._prev_result ** 2)


class ReLULayer:
    def __call__(self, input_feats: np.ndarray) -> np.ndarray:
        self._prev_result = np.maximum(0, input_feats)
        print(f'ReLU Activation: Output Shape: {self._prev_result.shape}, Output: {self._prev_result[:5]}')  # Debugging print
        return self._prev_result

    def backward(self, upstream_grad: np.ndarray) -> np.ndarray:
        # Clip upstream_grad to prevent invalid values
        upstream_grad = np.clip(upstream_grad, -1e10, 1e10)
        result = upstream_grad * (self._prev_result > 0)
        print(f'ReLU Backward: Result Shape: {result.shape}, Result: {result[:5]}')  # Debugging print
        return result


class SingleLayerPerceptron:
    def __init__(self, input_size, learning_rate=0.01, epochs=1000):
        self.weights = np.zeros(input_size + 1)  # +1 for bias
        self.learning_rate = learning_rate
        self.epochs = epochs

    @staticmethod
    def activation_function(x):
        return 1 if x >= 0 else 0

    def predict(self, inputs):
        summation = np.dot(inputs, self.weights[1:]) + self.weights[0]
        return self.activation_function(summation)

    def fit(self, training_inputs, labels):
        for epoch in range(self.epochs):
            for inputs, label in zip(training_inputs, labels):
                prediction = self.predict(inputs)
                self.weights[1:] += self.learning_rate * (label - prediction) * inputs
                self.weights[0] += self.learning_rate * (label - prediction)


class MLPRegressor(BaseRegressor):
    """
    Multi-layer perceptron regressor with modular layer definition, configurable activation and L2 regularization.

    Parameters
    ----------
    hidden_layer_sizes : Sequence[int]
        Number of neurons in each hidden layer
    lr : float
        Learning rate
    epochs : int
        Number of epochs to train for
    random_state : Optional[int]
        Random seed for layer initialization
    alpha : float
        Regularization parameter
    activation : Optional[str]
        Activation function to use. Can be 'relu', 'tanh' or 'sigmoid'
    """

    def __init__(self, hidden_layer_sizes: Sequence[int] = (3, 5, 3), lr: float = 0.01, epochs: int = 100,
                 random_state: Optional[int] = None, alpha: float = 0.0001, activation: Optional[str] = 'tanh'):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.lr = lr
        self.epochs = epochs
        self.layers_ = None
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)
        self.alpha = alpha
        self.activation = activation

    def fit(self, input_feats: np.array, targets: np.array):
        in_size = input_feats.shape[1]
        targets = targets.reshape(-1, 1)

        self.layers_ = []
        for size in self.hidden_layer_sizes:
            self.layers_.append(ModularLinearLayer(in_size, size, self.rng))
            in_size = size

            if self.activation == 'tanh':
                self.layers_.append(TanhLayer())

            elif self.activation == 'relu':
                self.layers_.append(ReLULayer())

        self.layers_.append(ModularLinearLayer(in_size, 1, self.rng))

        # Gradient descent. For each batch...
        for epoch in range(0, self.epochs):
            # TODO Implement gradient descent

            # Forward pass
            output = input_feats
            for layer in self.layers_:
                output = layer(output)

            # Calculate loss and its gradient
            loss_grad = output - targets

            # Backpropagation of gradients
            for layer in reversed(self.layers_):
                if isinstance(layer, ModularLinearLayer):
                    loss_grad = layer.backward(loss_grad, self.alpha)
                else:
                    loss_grad = layer.backward(loss_grad)

            # Update weights and biases in each layer according to their gradients
            for layer in self.layers_:
                if isinstance(layer, ModularLinearLayer):
                    layer.update(self.lr)

        return self

    def predict(self, input_feats: np.array):
        output = input_feats
        for layer in self.layers_:
            output = layer(output)
        return output


def softmax(input_feats: np.array) -> np.array:
    exp_in = np.exp(input_feats - np.max(input_feats, axis=1, keepdims=True))
    return exp_in / exp_in.sum(axis=1, keepdims=True)


def cross_entropy_loss(output, targets):
    return -np.sum(targets * np.log(output)) / targets.shape[0]


class MLPClassifier(BaseClassifier):
    def __init__(self, hidden_layer_sizes: Sequence[int] = (3, 5, 3), lr: float = 0.01, epochs: int = 100,
                 random_state: Optional[int] = None, alpha: float = 0.0001, activation: Optional[str] = 'tanh'):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.lr = lr
        self.epochs = epochs
        self.layers_ = None
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)
        self.alpha = alpha
        self.activation = activation

    def fit(self, input_feats: np.array, targets: np.array):
        in_size = input_feats.shape[1]
        out_size = targets.shape[1]

        self.layers_ = []
        for size in self.hidden_layer_sizes:
            self.layers_.append(ModularLinearLayer(in_size, size, self.rng))
            in_size = size
            if self.activation == 'tanh':
                self.layers_.append(TanhLayer())
            elif self.activation == 'relu':
                self.layers_.append(ReLULayer())

        self.layers_.append(ModularLinearLayer(in_size, out_size, self.rng))  # Classification output

        for epoch in range(0, self.epochs):
            output = input_feats
            for layer in self.layers_:
                output = layer(output)

                if output is None:
                    raise ValueError("Layer output is None, check layer implementations.")

            output = softmax(output)
            loss_grad = output - targets

            for layer in reversed(self.layers_):
                if isinstance(layer, ModularLinearLayer):
                    loss_grad = layer.backward(loss_grad, self.alpha)
                else:
                    loss_grad = layer.backward(loss_grad)

            for layer in self.layers_:
                if isinstance(layer, ModularLinearLayer):
                    layer.update(self.lr)

        return self

    def predict(self, input_feats):
        output = input_feats
        for layer in self.layers_:
            output = layer(output)
        return np.argmax(softmax(output), axis=1)