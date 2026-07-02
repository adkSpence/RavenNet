# Raven-Net

Raven-Net is a Python collection of classic machine learning algorithms implemented from scratch (NumPy only, no scikit-learn), built as coursework for `Machine Learning Lab 2024` at Universität Passau.

## Project Structure

```
src/            Core library — models, preprocessing, metrics, utilities
experiments/    Jupyter notebooks applying each model to real datasets
hackathon/      Hackathon task notebooks and solutions
```

## Roadmap

- [x] Linear Regression (OLS + SGD)
- [x] Logistic Regression (binary + multiclass)
- [x] K-Means Clustering
- [x] Decision Tree
- [x] Random Forest / Gradient Boosting
- [x] Support Vector Machine (classification + regression)
- [x] Multinomial Naive Bayes
- [x] Multilayer Perceptron (regression + classification)
- [x] Convolutional Neural Network

## API Reference

All estimators follow a common `fit` / `predict` interface, defined by the base classes in [`src/base.py`](src/base.py): `BaseEstimator`, `BaseTransformer`, `BaseClassifier`, and `BaseRegressor`.

### Linear Models — [`src/linear.py`](src/linear.py)

- **`LinearRegressor`** — ordinary least squares via the normal equation.
- **`SGDRegression`** — linear regression trained with (mini-batch) stochastic gradient descent.
- **`LogisticRegressor`** — binary logistic regression trained with gradient descent.
- **`MultiClassLogisticRegression`** — one-vs-rest logistic regression for multiclass problems.

### Decision Tree — [`src/tree.py`](src/tree.py)

- **`DecisionTree`** — classifier built by recursive entropy/information-gain splits, with `min_samples_split` and `max_depth` controls.

### Ensembles — [`src/ensemble.py`](src/ensemble.py)

- **`RandomForestClassifier`** — bagged ensemble of decision trees with bootstrap sampling and random feature subsets.
- **`GradientBoostingClassifier`** — additive ensemble of trees trained to correct the residual error of prior stages.

### Support Vector Machines — [`src/svm.py`](src/svm.py)

- **`SVC`** — linear-kernel support vector classifier trained with sub-gradient descent.
- **`SVR`** — support vector regressor, extending `SVC`.

### Naive Bayes — [`src/naive_bayes.py`](src/naive_bayes.py)

- **`MultinomialNaiveBayes`** — Laplace-smoothed multinomial Naive Bayes for document/count data.

### Clustering — [`src/clustering.py`](src/clustering.py)

- **`KMeans`** — Lloyd's algorithm with configurable initialization, convergence tolerance, `inertia` scoring, and an `elbow_method` helper for choosing `k`.

### Neural Networks — [`src/mlp.py`](src/mlp.py)

- **`ModularLinearLayer`**, **`TanhLayer`**, **`ReLULayer`** — composable layers with forward (`__call__`) and `backward` passes for building custom networks.
- **`SingleLayerPerceptron`** — single-layer perceptron with a step activation function.
- **`MLPRegressor`** — configurable-depth multilayer perceptron for regression.
- **`MLPClassifier`** — configurable-depth multilayer perceptron for classification, trained with softmax + cross-entropy loss.

### Convolutional Neural Network — [`src/cnn.py`](src/cnn.py)

- **`ConvLayer`** — 2D convolutional layer with configurable channels, kernel size, stride, and padding.
- **`PoolingLayer`** — max-pooling layer.
- **`SoftmaxLayer`** — softmax activation layer.
- **`CNNClassifier`** — end-to-end classifier composed of `ConvLayer`/`PoolingLayer` stacks.

### Preprocessing — [`src/preprocessing.py`](src/preprocessing.py)

- **`StandardScaler`** — feature standardization (zero mean, unit variance).
- **`tokenize` / `tokenize_doc` / `build_vocabulary` / `vectorize`** — bag-of-words text preprocessing pipeline.
- **`build_dtm_incremental` / `build_complete_dtm` / `read_batch_docs`** — batched document-term matrix construction for large text corpora.
- **`create_label_encoder` / `encode_labels`** — categorical label encoding.

### Metrics — [`src/metrics.py`](src/metrics.py)

- **`accuracy_score`** — classification accuracy.

### Utilities — [`src/util.py`](src/util.py)

- **`train_test_split`** — split features/targets into train and test sets.
- **`normalize`** — min-max normalize a feature array.
- **`make_classification` / `make_regression`** — synthetic dataset generators for quick testing.
- **`stochastic_gradient_descent`** — standalone SGD optimizer.
- **`load_data_folders`** — load labeled documents from a directory of category folders.
- **`safe_indexing`** — index arrays or DataFrames uniformly.

## Experiments

The [`experiments/`](experiments/) directory contains notebooks that apply each algorithm to real datasets (heart disease, auto-mpg, bank marketing, student performance, medical insurance, 20-newsgroups, and more), including a from-scratch CNN and K-Means experiment.

## License

MIT — see [LICENSE](LICENSE).
