"""Unit tests for neural network architectures, dataset, and trainer."""

import torch
import numpy as np
import pandas as pd

from bilevel_milp_dnn.models.layers import PassThroughLayer
from bilevel_milp_dnn.models.networks import LinModel, LinModelPassThrough
from bilevel_milp_dnn.models.dataset import BilevelDataset
from bilevel_milp_dnn.models.trainer import BilevelTrainer


def test_passthrough_layer():
    layer = PassThroughLayer(input_size=3)
    mask = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64)
    x = torch.tensor([5.0, 10.0, 15.0], dtype=torch.float64)
    out = layer(mask, x)
    expected = torch.tensor([5.0, 0.0, 15.0], dtype=torch.float64)
    assert torch.allclose(out, expected)


def test_lin_model_forward():
    model = LinModel(input_size=10, red_factor=2, dropout=0.1)
    x = torch.randn(4, 10, dtype=torch.float64)
    out = model(x)
    assert out.shape == (4, 1)


def test_lin_model_passthrough_forward():
    model = LinModelPassThrough(input_size=10, int_input_size=5, red_factor=2)
    x = torch.randn(4, 10, dtype=torch.float64)
    int_mask = torch.ones(4, 5, dtype=torch.float64)
    out = model(x, int_mask)
    assert out.shape == (4, 1)


def test_bilevel_dataset():
    feats = np.random.randn(20, 5)
    labels = np.random.randn(20)
    int_feats = np.random.randint(0, 2, (20, 3))

    ds = BilevelDataset(feats, labels, int_features=int_feats)
    assert len(ds) == 20

    feat, int_feat, target = ds[0]
    assert feat.shape == (5,)
    assert int_feat.shape == (3,)
    assert target.shape == (1,)


def test_trainer_run_training_loop():

    np.random.seed(42)
    df_samples = pd.DataFrame(np.random.randn(50, 6))  # 5 features + 1 label
    inputs = np.random.randn(5, 5)
    objs = np.random.randn(5)

    trainer = BilevelTrainer(learning_rate=0.01)
    right_obj, guessed_idx, tr_loss, te_loss = trainer.run_training_loop(
        samples_df=df_samples,
        n_train=30,
        epochs=3,
        batch_size=10,
        inputs=inputs,
        objs=objs,
        red_factor=2,
    )
    assert right_obj in (0, 1)
    assert 0 <= guessed_idx < 5
    assert len(tr_loss) == 3
    assert len(te_loss) == 3
