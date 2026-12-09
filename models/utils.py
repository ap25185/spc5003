"""
utils.py - shared helper functions used by all four model notebooks.

Keeping these in one module means no function is written twice and every notebook splits, scales, scores and plots its data in exactly the same way.

Contents
--------
Data handling : train_val_test_split, StandardScaler
Activations   : sigmoid
Metrics       : r2_score, accuracy, confusion_matrix, precision_recall
Plotting      : plot_curves, plot_confusion_matrix, plot_decision_regions
PyTorch       : train_torch_model, predict_classes
"""

import os

import numpy as np
import matplotlib.pyplot as plt
import torch


# Data handling

def train_val_test_split(X, y, frac_train=0.6, frac_val=0.2, seed=0):
    """Shuffle the examples, then split them into training, validation and test sets.

    X          : array of inputs, one example per row (or per image)
    y          : array of targets, one per example
    frac_train : fraction of examples used for training
    frac_val   : fraction used for validation (the rest becomes the test set)
    seed       : random seed, so the split is identical every time the notebook runs
    """
    rng = np.random.default_rng(seed)
    n = len(X)                                    # total number of examples
    idx = rng.permutation(n)                      # the numbers 0 n-1 in a random order
    n_train = int(frac_train * n)                 # how many examples go to training
    n_val = int(frac_val * n)                     # how many go to validation
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]              # everything left over
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx], X[test_idx], y[test_idx]


class StandardScaler:
    """Rescale every feature to have mean 0 and standard deviation 1.

    The mean and standard deviation are learned from the TRAINING data only
    (fit), then the same numbers are reused on the validation and test data
    (transform). This stops information about those sets leaking into training.
    """

    def __init__(self):
        self.mean = None    # mean of each feature (one value per column), set by fit
        self.std = None     # standard deviation of each feature, set by fit

    def fit(self, X):
        self.mean = X.mean(axis=0)    # axis=0 -> average down each column
        self.std = X.std(axis=0)
        return self

    def transform(self, X):
        return (X - self.mean) / self.std

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# Activations

def sigmoid(z):
    """Squash any real number into the range (0, 1) so it can be read as a probability.

    z is clipped to [-500, 500] first so that np.exp never overflows.
    """
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


# Metrics

def r2_score(y_true, y_pred):
    """R^2: the fraction of the variation in y_true that the predictions explain.

    1 = perfect predictions, 0 = no better than always predicting the mean.
    """
    ss_res = np.sum((y_true - y_pred) ** 2)              # leftover (residual) error
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)     # total variation around the mean
    return 1 - ss_res / ss_tot


def accuracy(y_true, y_pred):
    """Fraction of examples whose predicted class equals the true class."""
    return np.mean(np.asarray(y_true) == np.asarray(y_pred))


def confusion_matrix(y_true, y_pred, n_classes):
    """Count predictions in an n_classes x n_classes table.

    Row i, column j = number of examples whose TRUE class is i and PREDICTED class is j,
    so correct predictions sit on the diagonal.
    """
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)):
        cm[t, p] += 1
    return cm


def precision_recall(cm):
    """Precision and recall for every class, read off a confusion matrix.

    precision[k] = of the examples PREDICTED as class k, the fraction that really are k
    recall[k]    = of the examples that REALLY are class k, the fraction we predicted as k
    """
    correct = np.diag(cm)                                    # diagonal = correct counts
    precision = correct / np.maximum(cm.sum(axis=0), 1)      # column sums = predicted counts
    recall = correct / np.maximum(cm.sum(axis=1), 1)         # row sums = actual counts
    return precision, recall


# Plotting

def _save(fig, save_path):
    """Save a figure to save_path (creating its folder if needed). Does nothing if save_path is None."""
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")


def plot_curves(train_values, val_values, ylabel="Cost $J$", title="", log_scale=False, save_path=None):
    """Plot a training curve and a validation curve against epoch (used for both cost and accuracy)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(train_values, lw=2, label="training")
    ax.plot(val_values, lw=2, label="validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log_scale:
        ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


def plot_confusion_matrix(cm, class_names, title="Confusion matrix (test set)", save_path=None):
    """Draw a confusion matrix as a coloured grid with the count written in each cell."""
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(1.6 * n + 1.5, 1.4 * n + 1.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(n):              # i = true class (row)
        for j in range(n):          # j = predicted class (column)
            colour = "white" if cm[i, j] > cm.max() / 2 else "black"   # readable on dark cells
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color=colour)
    ax.set_xticks(range(n), class_names)
    ax.set_yticks(range(n), class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


def plot_decision_regions(predict_fn, X, y, class_names, xlabel, ylabel, title="", save_path=None):
    """Colour a 2D feature space by the model's predicted class, with the data points on top.

    predict_fn : function that takes an (N, 2) array of raw feature values and returns N class labels
    X, y       : the points to draw (raw features and true classes)
    """
    # A fine grid covering the data, with a small margin around it
    pad_x = 0.05 * (X[:, 0].max() - X[:, 0].min())
    pad_y = 0.05 * (X[:, 1].max() - X[:, 1].min())
    g1, g2 = np.meshgrid(np.linspace(X[:, 0].min() - pad_x, X[:, 0].max() + pad_x, 300),
                         np.linspace(X[:, 1].min() - pad_y, X[:, 1].max() + pad_y, 300))
    grid = np.c_[g1.ravel(), g2.ravel()]                 # every grid point as one row (x, y)
    regions = predict_fn(grid).reshape(g1.shape)         # predicted class at every grid point

    n = len(class_names)
    colours = plt.cm.tab10(np.arange(n))                 # one colour per class
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.contourf(g1, g2, regions, levels=np.arange(n + 1) - 0.5, colors=colours, alpha=0.25)
    for k, name in enumerate(class_names):
        ax.scatter(X[y == k, 0], X[y == k, 1], s=12, color=colours[k], label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


# PyTorch helpers 

def predict_classes(model, X):
    """Predicted class for every example: the output neuron with the highest score."""
    with torch.no_grad():                    # only predicting, so don't record gradients
        return model(X).argmax(dim=1).numpy()


def train_torch_model(model, loss_fn, optimiser, X_train, y_train, X_val, y_val,
                      n_epochs, batch_size=32, seed=0, print_every=10):
    """Train a PyTorch classifier with mini-batch gradient descent.

    Every epoch the training data is shuffled and split into mini-batches; the
    weights are updated once per mini-batch with the usual five steps
    (forward pass, cost, zero_grad, backward, step). At the end of each epoch the
    cost and accuracy are measured on the WHOLE training and validation sets.

    Returns a dictionary of lists: train_loss, val_loss, train_acc, val_acc (one entry per epoch).
    """
    torch.manual_seed(seed)                  # makes the mini batch shuffling repeatable
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    n = len(X_train)                         # number of training examples

    for epoch in range(n_epochs):
        perm = torch.randperm(n)             # a new random order every epoch
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]          # indices in this mini-batch
            scores = model(X_train[idx])                  # 1. forward pass
            J = loss_fn(scores, y_train[idx])             # 2. cost on the mini-batch
            optimiser.zero_grad()                         # 3. clear old gradients
            J.backward()                                  # 4. backprop: compute dJ/dw for every weight
            optimiser.step()                              # 5. update every weight

        # End of epoch: measure (no training) on the full training and validation sets
        with torch.no_grad():
            history["train_loss"].append(loss_fn(model(X_train), y_train).item())
            history["val_loss"].append(loss_fn(model(X_val), y_val).item())
        history["train_acc"].append(accuracy(y_train.numpy(), predict_classes(model, X_train)))
        history["val_acc"].append(accuracy(y_val.numpy(), predict_classes(model, X_val)))

        if (epoch + 1) % print_every == 0 or epoch == 0:
            print(f"epoch {epoch + 1:4d}:  train cost {history['train_loss'][-1]:.4f}, "
                  f"val cost {history['val_loss'][-1]:.4f}, val accuracy {history['val_acc'][-1]:.3f}")
    return history