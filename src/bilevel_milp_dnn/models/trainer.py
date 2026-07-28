"""Trainer and experiment execution manager for Bilevel DNN models."""

from typing import Tuple, Dict, Any, Optional, List
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .networks import LinModel, LinModelPassThrough
from .dataset import BilevelDataset


class BilevelTrainer:
    """Trainer class for managing DNN model training and evaluation."""

    def __init__(
        self,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-8,
        device: Optional[str] = None,
        dtype: torch.dtype = torch.float64,
    ):
        """Initialize BilevelTrainer.

        Parameters
        ----------
        learning_rate : float, default=0.001
            Learning rate for Adam optimizer.
        weight_decay : float, default=1e-8
            Weight decay for Adam optimizer.
        device : str, optional
            Device name ('cpu', 'cuda', 'mps'). Defaults to auto-detect.
        dtype : torch.dtype, default=torch.float64
            PyTorch tensor datatype.
        """
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.dtype = dtype

        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            ):
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

    def train_epoch(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        has_int_features: bool = False,
    ) -> float:
        """Run one training epoch."""
        model.train()
        epoch_losses: List[float] = []

        for batch in dataloader:
            optimizer.zero_grad()
            if has_int_features:
                pts, ints, labels = batch
                pts = pts.to(self.device)
                ints = ints.to(self.device)
                labels = labels.to(self.device)
                preds = model(pts, ints)
            else:
                pts, labels = batch
                pts = pts.to(self.device)
                labels = labels.to(self.device)
                preds = model(pts)

            loss = loss_fn(preds, labels)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        return float(np.mean(epoch_losses)) if epoch_losses else 0.0

    def eval_epoch(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        loss_fn: nn.Module,
        has_int_features: bool = False,
    ) -> float:
        """Evaluate model on test dataset."""
        model.eval()
        epoch_losses: List[float] = []

        with torch.no_grad():
            for batch in dataloader:
                if has_int_features:
                    pts, ints, labels = batch
                    pts = pts.to(self.device)
                    ints = ints.to(self.device)
                    labels = labels.to(self.device)
                    preds = model(pts, ints)
                else:
                    pts, labels = batch
                    pts = pts.to(self.device)
                    labels = labels.to(self.device)
                    preds = model(pts)

                loss = loss_fn(preds, labels)
                epoch_losses.append(loss.item())

        return float(np.mean(epoch_losses)) if epoch_losses else 0.0

    def run_training_loop(
        self,
        samples_df: pd.DataFrame,
        n_train: int,
        epochs: int,
        batch_size: int,
        inputs: np.ndarray,
        objs: np.ndarray,
        int_samples_df: Optional[pd.DataFrame] = None,
        int_inputs: Optional[np.ndarray] = None,
        dropout: float = 0.0,
        red_factor: int = 2,
    ) -> Tuple[int, int, np.ndarray, np.ndarray]:
        """Execute a full training loop and bilevel objective evaluation.

        Returns
        -------
        Tuple[int, int, np.ndarray, np.ndarray]
            - right_obj: 1 if predicted min objective index matches true min
            - guessed_min_idx: Index of predicted minimum objective
            - train_losses: Array of training losses per epoch
            - test_losses: Array of test losses per epoch
        """
        train_samples = samples_df.iloc[:n_train]
        test_samples = samples_df.iloc[n_train:]
        combined = np.vstack((train_samples.values, test_samples.values))

        scaler = StandardScaler()
        scaler.fit(combined)

        scaled_train = scaler.transform(train_samples.values)
        scaled_test = scaler.transform(test_samples.values)

        has_int = int_samples_df is not None and int_inputs is not None

        if has_int:
            train_int = int_samples_df.iloc[:n_train].values
            test_int = int_samples_df.iloc[n_train:].values

            train_ds = BilevelDataset(
                scaled_train[:, :-1],
                scaled_train[:, -1],
                int_features=train_int,
                dtype=self.dtype,
            )
            test_ds = BilevelDataset(
                scaled_test[:, :-1],
                scaled_test[:, -1],
                int_features=test_int,
                dtype=self.dtype,
            )

            model = LinModelPassThrough(
                input_size=scaled_train.shape[1] - 1,
                int_input_size=int_samples_df.shape[1],
                red_factor=red_factor,
                dropout=dropout,
                dtype=self.dtype,
            ).to(self.device)
        else:
            train_ds = BilevelDataset(
                scaled_train[:, :-1], scaled_train[:, -1], dtype=self.dtype
            )
            test_ds = BilevelDataset(
                scaled_test[:, :-1], scaled_test[:, -1], dtype=self.dtype
            )

            model = LinModel(
                input_size=scaled_train.shape[1] - 1,
                red_factor=red_factor,
                dropout=dropout,
                dtype=self.dtype,
            ).to(self.device)

        loss_fn = nn.MSELoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True
        )
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False
        )

        train_losses: List[float] = []
        test_losses: List[float] = []

        for _ in range(epochs):
            tr_loss = self.train_epoch(
                model,
                train_loader,
                optimizer,
                loss_fn,
                has_int_features=has_int,
            )
            te_loss = self.eval_epoch(
                model, test_loader, loss_fn, has_int_features=has_int
            )

            train_losses.append(tr_loss)
            test_losses.append(te_loss)

        # Evaluate bilevel predictions
        scaled_inputs = scaler.transform(
            np.hstack((inputs, objs.reshape(-1, 1)))
        )
        if has_int:
            eval_ds = BilevelDataset(
                scaled_inputs[:, :-1],
                scaled_inputs[:, -1],
                int_features=int_inputs,
                dtype=self.dtype,
            )
        else:
            eval_ds = BilevelDataset(
                scaled_inputs[:, :-1], scaled_inputs[:, -1], dtype=self.dtype
            )

        eval_loader = DataLoader(eval_ds, batch_size=1, shuffle=False)
        model.eval()
        pred_objs: List[float] = []
        true_objs: List[float] = []

        with torch.no_grad():
            for batch in eval_loader:
                if has_int:
                    pts, ints, labels = batch
                    preds = model(pts.to(self.device), ints.to(self.device))
                else:
                    pts, labels = batch
                    preds = model(pts.to(self.device))

                pred_objs.append(preds.cpu().numpy().item())
                true_objs.append(labels.numpy().item())

        pred_objs_arr = np.array(pred_objs)
        true_objs_arr = np.array(true_objs)

        guessed_idx = int(np.argmin(pred_objs_arr))
        true_idx = int(np.argmin(true_objs_arr))
        right_obj = 1 if guessed_idx == true_idx else 0

        return (
            right_obj,
            guessed_idx,
            np.array(train_losses),
            np.array(test_losses),
        )

    def run_experiment(
        self,
        samples_df: pd.DataFrame,
        inputs: np.ndarray,
        objs: np.ndarray,
        n_train: int,
        runs: int = 100,
        epochs: int = 100,
        batch_size: int = 32,
        dropout: float = 0.0,
        red_factor: int = 2,
        int_samples_df: Optional[pd.DataFrame] = None,
        int_inputs: Optional[np.ndarray] = None,
        save_prefix: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute multiple experiment runs and aggregate results."""
        train_losses_matrix = np.zeros((runs, epochs))
        test_losses_matrix = np.zeros((runs, epochs))
        guessed_objs = np.zeros(runs + 1)
        total_right = 0

        for r in range(runs):
            right_obj, guessed_idx, tr_loss, te_loss = self.run_training_loop(
                samples_df=samples_df,
                n_train=n_train,
                epochs=epochs,
                batch_size=batch_size,
                inputs=inputs,
                objs=objs,
                int_samples_df=int_samples_df,
                int_inputs=int_inputs,
                dropout=dropout,
                red_factor=red_factor,
            )
            train_losses_matrix[r, :] = tr_loss
            test_losses_matrix[r, :] = te_loss
            guessed_objs[r] = guessed_idx
            total_right += right_obj

        guessed_objs[-1] = np.argmin(objs)
        accuracy = total_right / runs

        results = {
            "accuracy": accuracy,
            "total_right": total_right,
            "runs": runs,
            "guessed_objs": guessed_objs,
            "train_losses": train_losses_matrix,
            "test_losses": test_losses_matrix,
        }

        if save_prefix:
            np.savetxt(
                f"{save_prefix}bilevel_pred_objs.csv",
                guessed_objs,
                delimiter=",",
            )
            np.savetxt(
                f"{save_prefix}train_losses.csv",
                train_losses_matrix,
                delimiter=",",
            )
            np.savetxt(
                f"{save_prefix}test_losses.csv",
                test_losses_matrix,
                delimiter=",",
            )

        return results
