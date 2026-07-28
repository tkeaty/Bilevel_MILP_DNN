"""Flux Variability Analysis (FVA) module for Gurobi and COBRA models."""

from typing import Tuple, Union
import numpy as np


try:
    import gurobipy as grb
    HAS_GUROBI = True
except ImportError:
    HAS_GUROBI = False

try:
    import cobra
    HAS_COBRA = True
except ImportError:
    HAS_COBRA = False


def run_gurobi_fva(model: "grb.Model") -> Tuple[np.ndarray, np.ndarray]:
    """Run Flux Variability Analysis on a Gurobi model.

    Parameters
    ----------
    model : grb.Model
        The Gurobi model object.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (upper_bounds, lower_bounds) for all variables in the model.
    """
    if not HAS_GUROBI:
        raise ImportError("gurobipy is required for run_gurobi_fva.")

    vars_list = model.getVars()
    n_vars = len(vars_list)
    maxes = np.zeros(n_vars)
    mins = np.zeros(n_vars)

    prev_output_flag = model.getParamInfo("OutputFlag")[2]
    model.setParam("OutputFlag", False)

    # Maximize each variable
    for i, v in enumerate(vars_list):
        model.setObjective(v, grb.GRB.MAXIMIZE)
        model.update()
        model.optimize()
        if model.status == grb.GRB.OPTIMAL:
            maxes[i] = model.objVal
        else:
            maxes[i] = v.UB

    # Minimize each variable
    for i, v in enumerate(vars_list):
        model.setObjective(v, grb.GRB.MINIMIZE)
        model.update()
        model.optimize()
        if model.status == grb.GRB.OPTIMAL:
            mins[i] = model.objVal
        else:
            mins[i] = v.LB

    # Clean up negative zeros
    maxes[maxes == -0.0] = 0.0
    mins[mins == -0.0] = 0.0

    model.setParam("OutputFlag", prev_output_flag)
    return maxes, mins


def run_fva(
    model: Union["grb.Model", "cobra.Model"],
    fraction_of_optimum: float = 0.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate feasible bounds for variables using FVA.

    Parameters
    ----------
    model : grb.Model or cobra.Model
        The optimization model.
    fraction_of_optimum : float, default=0.0
        Fraction of optimum to retain if using COBRApy.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Tuple of (upper_bounds, lower_bounds).
    """
    if HAS_GUROBI and isinstance(model, grb.Model):
        return run_gurobi_fva(model)
    elif HAS_COBRA and isinstance(model, cobra.Model):
        fva_df = cobra.flux_analysis.flux_variability_analysis(
            model, fraction_of_optimum=fraction_of_optimum
        )
        return fva_df.maximum.to_numpy(), fva_df.minimum.to_numpy()
    else:
        raise TypeError(f"Unsupported model type: {type(model)}")
