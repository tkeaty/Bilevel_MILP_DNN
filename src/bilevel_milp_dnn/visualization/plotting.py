"""Plotting and visualization routines for Bilevel MILP DNN experiments."""

from typing import List, Optional, Union
import os
import numpy as np
import matplotlib.pyplot as plt


def plot_loss_curves(
    train_losses: np.ndarray,
    test_losses: np.ndarray,
    title: str = "Training and Test Loss Progress",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot training and testing loss curves with mean and std shaded area.

    Parameters
    ----------
    train_losses : np.ndarray
        Array of shape (runs, epochs).
    test_losses : np.ndarray
        Array of shape (runs, epochs).
    title : str
        Chart title.
    save_path : str, optional
        Path to save image output file.

    Returns
    -------
    plt.Figure
        Matplotlib figure instance.
    """
    train_mean = np.mean(train_losses, axis=0)
    train_std = np.std(train_losses, axis=0)

    test_mean = np.mean(test_losses, axis=0)
    test_std = np.std(test_losses, axis=0)

    fig, ax = plt.subplots(figsize=(8, 6))
    epochs_range = range(1, len(train_mean) + 1)

    ax.plot(epochs_range, train_mean, label="Train Loss Mean", color="blue")
    ax.fill_between(
        epochs_range,
        train_mean - train_std,
        train_mean + train_std,
        color="blue",
        alpha=0.15,
    )

    ax.plot(epochs_range, test_mean, label="Test Loss Mean", color="green")
    ax.fill_between(
        epochs_range,
        test_mean - test_std,
        test_mean + test_std,
        color="green",
        alpha=0.15,
    )

    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(True, linestyle="--", alpha=0.5)

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=300)

    return fig


def plot_accuracy_vs_factor(
    factors: List[Union[int, float]],
    accuracies: List[float],
    title: str = "Bilevel Objective Prediction Accuracy",
    xlabel: str = "Layer Size Reduction Factor",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot prediction accuracy as a function of reduction factor.

    Parameters
    ----------
    factors : list
        List of hyperparameter values or reduction factors.
    accuracies : list
        Corresponding accuracy values (0.0 to 1.0).
    title : str
        Plot title.
    xlabel : str
        X-axis label.
    save_path : str, optional
        File path to save the generated figure.

    Returns
    -------
    plt.Figure
        Matplotlib figure instance.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(factors, accuracies, marker="o", linewidth=2, color="crimson")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.set_xticks(factors)
    ax.set_xticklabels([str(f) for f in factors])
    ax.grid(True, linestyle="--", alpha=0.5)

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=300)

    return fig


def plot_loss_boxplots(
    loss_data: List[np.ndarray],
    labels: List[str],
    title: str = "Loss Distribution",
    ylabel: str = "Final Loss",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Create box plots comparing loss distributions across configs.

    Parameters
    ----------
    loss_data : list of np.ndarray
        List of 1D arrays containing loss values for each configuration.
    labels : list of str
        Labels for each boxplot.
    title : str
        Plot title.
    ylabel : str
        Y-axis label.
    save_path : str, optional
        File path to save figure.

    Returns
    -------
    plt.Figure
        Matplotlib figure instance.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.boxplot(loss_data, tick_labels=labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.5)

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=300)

    return fig
