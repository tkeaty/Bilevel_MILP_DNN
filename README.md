# Bilevel MILP DNN

A production-grade Python package for sampling metabolic network constraints using **GapSPLIT** / **Flux Balance Analysis (FBA)** and training **Deep Neural Networks (DNNs)** for Bilevel MILP optimization tasks.

---

## 🌟 Key Features

- **Sampling Engine (`bilevel_milp_dnn.sampling`)**:
  - `GapSPLIT`: Convex and Mixed-Integer space-filling sampling algorithm (supporting both COBRApy and Gurobi direct backends).
  - `Gap-FBA`: Systematic exchange reaction knockouts and bounds perturbation sampling.
  - `FVA`: Unified Flux Variability Analysis interface for bounding convex/MILP models.

- **Deep Learning Suite (`bilevel_milp_dnn.models`)**:
  - `LinModel`: Configurable multi-layer perceptron (MLP) for predicting objective values from flux distributions.
  - `LinModelPassThrough`: Specialized network with integer/binary state pass-through masks.
  - `BilevelTrainer`: Full training loop management, metrics evaluation, and GPU/MPS/CPU device acceleration.
  - `BilevelDataset`: PyTorch `Dataset` for handling flux states and integer mask vectors.

- **Visualization (`bilevel_milp_dnn.visualization`)**:
  - Plot loss curves with mean and standard deviation shading.
  - Boxplots for hyperparameter sweep loss distributions.
  - Prediction accuracy versus network reduction factors.

- **CLI & Integration**:
  - Command line utility (`bilevel-dnn`) for sample generation and model training.
  - Full test suite built with `pytest`.

---

## 🚀 Installation

### Option 1: Virtual Environment Setup
```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies and package in editable mode
pip install -r requirements.txt
pip install -e .
```

---

## 💻 Quick Start & Python API

### 1. Sampling a Metabolic Model
```python
from bilevel_milp_dnn.sampling import sample_gapsplit, sample_gap_fba

# Sample 1,000 solution points using GapSPLIT
exchange_df, integer_df = sample_gapsplit("path/to/model.lp", n_points=1000, n_secondary=3)

# Save results
exchange_df.to_csv("exchange_samples.csv", index=False)
```

### 2. Training Neural Networks
```python
import pandas as pd
from bilevel_milp_dnn.sampling import sample_gap_fba
from bilevel_milp_dnn.models import BilevelTrainer

# Load continuous sample data
samples_df = pd.read_csv("exchange_samples.csv")

# Extract FBA ground truth
inputs, int_inputs, objs = sample_gap_fba("path/to/model.lp")

# Train model
trainer = BilevelTrainer(learning_rate=0.001)
results = trainer.run_experiment(
    samples_df=samples_df,
    inputs=inputs,
    objs=objs,
    n_train=1000,
    runs=10,
    epochs=50,
    batch_size=32,
    red_factor=2,
)

print(f"Prediction Accuracy: {results['accuracy'] * 100:.2f}%")
```

---

## 🛠️ Command Line Interface (CLI)

```bash
# Sample points using GapSPLIT
bilevel-dnn sample --model pao.lp --n-points 1000 --method gapsplit --output-prefix pao_out

# Train DNN model on sampled CSV
bilevel-dnn train --sample-csv pao_out_exch.csv --model-path pao.lp --n-train 800 --epochs 50
```

---

## 🧪 Running Tests

Run the test suite using `pytest`:
```bash
pytest tests/
```
