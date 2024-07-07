"""
Module for the Convolutional Neural Network (CNN) classifier (Session 11).
"""

from typing import Optional, Tuple, Sequence, Union

import numpy as np

from src.base import BaseClassifier
from src.mlp import ModularLinearLayer


class SoftmaxLayer:
    """
    Softmax layer for neural networks.
    """
    def __init__(self):
        self._prev_result = None

    def __call__(self, input_feats):
        self._prev_result = np.exp(input_feats) / np.sum(np.exp(input_feats), axis=1, keepdims=True)
        return self._prev_result

    def backward(self, upstream_grad):
        grad = self._prev_result * (1 - self._prev_result)
        return upstream_grad * grad


def get_patches(arr: np.ndarray, patch_shape: Tuple[int, int], strides: Tuple[int, int]):
    """
    Extract patches from the input array.

    Args:
        arr (ndarray): Input array of shape (batch_size, height, width, channels).
        patch_shape (tuple): Shape of the patches (patch_height, patch_width).
        strides (tuple): Strides for extracting patches (stride_height, stride_width).

    Returns:
        patches (ndarray): Extracted patches of shape
                           (batch_size, num_patches_y, num_patches_x, patch_height, patch_width, channels).
    """
    batch_size, height, width, channels = arr.shape
    patch_height, patch_width = patch_shape
    stride_height, stride_width = strides

    # Calculate the number of patches along each dimension
    num_patches_y = (height - patch_height) // stride_height + 1
    num_patches_x = (width - patch_width) // stride_width + 1

    # Initialize an array to hold the patches
    patches = np.zeros((batch_size, num_patches_y, num_patches_x, patch_height, patch_width, channels))

    # Extract patches
    for i in range(num_patches_y):
        for j in range(num_patches_x):
            patches[:, i, j, :, :, :] = arr[:,
                                            i * stride_height:i * stride_height + patch_height,
                                            j * stride_width:j * stride_width + patch_width,
                                            :]

    return patches


def pad_images(input_feats: np.ndarray, padding: int) -> np.ndarray:
    """
    Pad images with zeros.

    Args:
        input_feats (ndarray): Input array of shape (batch_size, height, width, channels).
        padding (int): Number of pixels to pad on each side.

    Returns:
        padded_feats (ndarray): Padded input array.
    """
    return np.pad(input_feats, ((0, 0), (padding, padding), (padding, padding), (0, 0)))


class ConvLayer:
    """
    Convolutional layer for neural networks.

    Attributes:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size (tuple): Size of the convolution kernel.
        stride (tuple): Stride of the convolution.
        padding (str): Padding mode ('valid' or 'same').
        weight_ (ndarray): Weights of the convolutional layer.
        bias_ (ndarray): Biases of the convolutional layer.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: Tuple[int, int],
                 stride: Tuple[int, int] = (1, 1), padding: str = 'same',
                 rng: np.random.RandomState = np.random.RandomState()):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        assert padding in ['valid', 'same'], 'Padding must be either "valid" or "same"'
        self.padding = padding
        spread = (1 / (in_channels * np.prod(kernel_size))) ** .5
        self.bias_ = rng.uniform(-spread, spread, size=(out_channels, 1)).squeeze()
        self.weight_ = rng.uniform(-spread, spread, size=(*kernel_size, in_channels, out_channels))
        self._bias_grad = None
        self._weight_grad = None
        self._prev_input = None

    def _pad(self, input_feats: np.ndarray, padding: Optional[int] = None) -> np.ndarray:
        """
        Pad the input with zeros.

        Args:
            input_feats (ndarray): Input array of shape (batch_size, height, width, channels).
            padding (int): Number of pixels to pad on each side.

        Returns:
            padded_feats (ndarray): Padded input array.
        """
        padding = self.kernel_size[0] // 2 if padding is None else padding
        return np.pad(input_feats, ((0, 0), (padding, padding), (padding, padding), (0, 0)))

    def get_output_shape(self, input_shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
        """
        Compute the output shape of the convolutional layer.

        Args:
            input_shape (tuple): Shape of the input (height, width, channels).

        Returns:
            output_shape (tuple): Shape of the output (height, width, channels).
        """
        if self.padding == 'same':
            return input_shape[0], input_shape[1], self.out_channels
        x1, y1, _ = input_shape
        x2, y2 = self.kernel_size
        return 1 + (x1 - x2) // self.stride[0], 1 + (y1 - y2) // self.stride[1], self.out_channels

    def __call__(self, input_feats: np.array) -> np.array:
        """
        Forward pass of the convolutional layer.

        Args:
            input_feats (ndarray): Input array of shape (batch_size, height, width, channels).

        Returns:
            output_feats (ndarray): Output array of the convolutional layer.
        """
        self._prev_input = input_feats
        if self.padding == 'same':
            input_feats = self._pad(input_feats)
        patches = get_patches(input_feats, self.kernel_size, self.stride)
        conv = np.einsum('bnmxyi,xyio->bnmo', patches, self.weight_)
        return conv + self.bias_

    def backward(self, upstream_grad: np.ndarray, alpha: Optional[float] = None) -> np.ndarray:
        """
        Backward pass of the convolutional layer.

        Args:
            upstream_grad (ndarray): Gradient of the loss with respect to the output of the layer.
            alpha (float): Regularization parameter.

        Returns:
            grad (ndarray): Gradient of the loss with respect to the input of the layer.
        """
        previous_input = self._pad(self._prev_input) if self.padding == 'same' else self._prev_input
        previous_input_patches = get_patches(previous_input, self.kernel_size, self.stride)

        self._weight_grad = np.einsum('bnmxyi,bnmo->xyio', previous_input_patches, upstream_grad)
        if alpha is not None:
            self._weight_grad += alpha * self.weight_

        self._bias_grad = np.sum(upstream_grad, axis=(0, 1, 2))

        padding = self.kernel_size[0] // 2 if self.padding == 'same' else self.kernel_size[0] - 1
        upstream_grad = self._pad(upstream_grad, padding)
        upstream_grad_patches = get_patches(upstream_grad, self.kernel_size, self.stride)

        weight_flipped = np.flip(self.weight_, axis=(0, 1))
        grad = np.einsum('xyio,bnmxyo->bnmi', weight_flipped, upstream_grad_patches)

        assert grad.shape == self._prev_input.shape, f'Need shape {self._prev_input.shape}, got {grad.shape}'
        return grad

    def update(self, lr: float) -> None:
        """
        Update the parameters of the convolutional layer.

        Args:
            lr (float): Learning rate.
        """
        self.weight_ -= lr * self._weight_grad
        self.bias_ -= lr * self._bias_grad


class PoolingLayer:
    """
    Pooling layer for neural networks.

    Attributes:
        kernel_size (tuple): Size of the pooling kernel.
        stride (tuple): Stride of the pooling.
        padding (int): Padding of the pooling.
    """
    def __init__(self, kernel_size: Tuple[int, int], stride: Tuple[int, int] = (2, 2), padding: int = 0):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        assert kernel_size <= stride, 'Pooling cannot be overlapping, i.e. kernel size cannot be greater than stride'

    def get_output_shape(self, input_shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
        """
        Compute the output shape of the pooling layer.

        Args:
            input_shape (tuple): Shape of the input (height, width, channels).

        Returns:
            output_shape (tuple): Shape of the output (height, width, channels).
        """
        x1, y1, out = input_shape
        x2, y2 = self.kernel_size
        return 1 + (x1 - x2) // self.stride[0], 1 + (y1 - y2) // self.stride[1], out

    def __call__(self, input_feats: np.array) -> np.array:
        """
        Forward pass of the pooling layer.

        Args:
            input_feats (ndarray): Input array of shape (batch_size, height, width, channels).

        Returns:
            output_feats (ndarray): Output array of the pooling layer.
        """
        self._previous_input = input_feats
        patches = get_patches(input_feats, self.kernel_size, self.stride)
        return np.max(patches, axis=(3, 4))

    def backward(self, upstream_grad: np.ndarray) -> np.ndarray:
        """
        Backward pass of the pooling layer.

        Args:
            upstream_grad (ndarray): Gradient of the loss with respect to the output of the layer.

        Returns:
            grad (ndarray): Gradient of the loss with respect to the input of the layer.
        """
        patches = get_patches(self._previous_input, self.kernel_size, self.stride)
        patches, upstream_grad = np.moveaxis(patches, -1, 1), np.moveaxis(upstream_grad, -1, 1)
        patches = np.reshape(patches, (*patches.shape[:-2], -1))

        grad = np.zeros_like(patches)
        index = patches == np.max(patches, axis=-1, keepdims=True)
        np.putmask(grad, index, upstream_grad)

        grad = np.reshape(grad, (*grad.shape[:-1], *self.kernel_size))
        grad = np.moveaxis(grad, 1, -1)

        grad = np.reshape(grad, (grad.shape[0], grad.shape[1] * grad.shape[3], grad.shape[2] * grad.shape[4], grad.shape[-1]))
        padding = self._previous_input.shape[1] - grad.shape[1], self._previous_input.shape[2] - grad.shape[2]
        grad = np.pad(grad, ((0, 0), (0, padding[0]), (0, padding[1]), (0, 0)))

        assert grad.shape == self._previous_input.shape, f'Need shape {self._previous_input.shape}, got {grad.shape}'
        return grad


class CNNClassifier(BaseClassifier):
    """
    Convolutional Neural Network (CNN) classifier.

    Attributes:
        layers (Sequence[Union[ConvLayer, PoolingLayer]]): Sequence of layers in the CNN.
        lr (float): Learning rate.
        epochs (int): Number of epochs to train.
        random_state (Optional[int]): Random state for reproducibility.
        alpha (float): Regularization parameter.
        batch_size (int): Batch size.
        input_shape (Tuple[int, int, int]): Shape of the input.
    """
    def __init__(self, layers: Sequence[Union[ConvLayer, PoolingLayer]], lr: float = 0.01, epochs: int = 50,
                 random_state: Optional[int] = None, alpha: float = 0.0001, batch_size: int = 32,
                 input_shape: Tuple[int, int, int] = (28, 28, 1)):
        self.layers = layers
        self.lr = lr
        self.epochs = epochs
        self.random_state = random_state
        self.rng_ = np.random.RandomState(random_state)
        self.out_layer_: Optional[ModularLinearLayer] = None
        self.softmax_layer_: Optional[SoftmaxLayer] = None
        self.alpha = alpha
        self.batch_size = batch_size
        self.input_shape = input_shape

    def _forward(self, input_feats: np.array):
        """
        Forward pass through the CNN.

        Args:
            input_feats (ndarray): Input array of shape (batch_size, height, width, channels).

        Returns:
            output_feats (ndarray): Output array of the CNN.
        """
        for layer in self.layers:
            input_feats = layer(input_feats)
        input_feats = np.reshape(input_feats, (input_feats.shape[0], -1))
        return self.softmax_layer_(self.out_layer_(input_feats))

    def _calculate_loss(self, logits: np.ndarray, targets: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Calculate the loss and its gradient.

        Args:
            logits (ndarray): Logits from the forward pass.
            targets (ndarray): True labels.

        Returns:
            loss (float): Computed loss value.
            loss_grad (ndarray): Gradient of the loss with respect to the logits.
        """
        loss = -np.sum(targets * np.log(logits)) / len(targets)
        loss += self.alpha / 2 * np.sum([np.square(layer.weight).sum() if hasattr(layer, 'weight') else 0 for layer in self.layers])
        loss_grad: np.ndarray = -1 * (targets - logits) / targets.shape[0]
        return loss, loss_grad

    def fit(self, input_feats: np.array, targets: np.array):
        """
        Train the CNN.

        Args:
            input_feats (ndarray): Input array of shape (batch_size, height, width, channels).
            targets (ndarray): True labels.
        """
        num_classes = len(np.unique(targets))
        targets = np.eye(num_classes, dtype=int)[targets]

        feat_shape = self.input_shape
        for layer in self.layers:
            feat_shape = layer.get_output_shape(feat_shape) if hasattr(layer, 'get_output_shape') else feat_shape

        self.out_layer_ = ModularLinearLayer(int(np.prod(feat_shape)), num_classes, self.rng_)
        self.softmax_layer_ = SoftmaxLayer()

        for epoch in range(0, self.epochs):
            indices = self.rng_.permutation(range(len(input_feats)))
            batches = np.arange(start=0, stop=len(input_feats), step=self.batch_size)[1:]
            for batch_idx in np.array_split(indices, batches):
                X_batch, y_batch = input_feats[batch_idx], targets[batch_idx]
                logits = self._forward(X_batch)
                batch_loss, grad = self._calculate_loss(logits, y_batch)

                grad = self.softmax_layer_.backward(grad)
                grad = self.out_layer_.backward(grad)
                grad = np.reshape(grad, [-1, *feat_shape])

                for layer in self.layers[::-1]:
                    grad = layer.backward(grad)

                for layer in self.layers:
                    if hasattr(layer, 'update'):
                        layer.update(self.lr)

                self.out_layer_.update(self.lr)

            if epoch % 1 == 0:
                loss, _ = self._calculate_loss(self._forward(input_feats), targets)
                print("Epoch {} Loss {}".format(epoch, round(loss, 4)))

        return self

    def predict(self, input_feats: np.array) -> np.array:
        """
        Predict the labels for the given input.

        Args:
            input_feats (ndarray): Input array of shape (batch_size, height, width, channels).

        Returns:
            predictions (ndarray): Predicted labels.
        """
        return self._forward(input_feats).argmax(axis=1)
