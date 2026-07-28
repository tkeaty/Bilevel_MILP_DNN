"""Gap-FBA sampling and variable classification module."""

from typing import Tuple, List, Dict, Union
import numpy as np

try:
    import gurobipy as grb

    HAS_GUROBI = True
except ImportError:
    HAS_GUROBI = False


def get_exchange_vars(
    model: "grb.Model",
) -> Tuple[List[str], Dict[str, int], List[int]]:
    """Identify exchange variables in a Gurobi model based on variable names.

    Parameters
    ----------
    model : grb.Model
        The Gurobi model instance.

    Returns
    -------
    Tuple[List[str], Dict[str, int], List[int]]
        - ex_vars: Names of exchange variables
        - ex_var_inds: Map of variable name to local index
        - ex_var_inds_glob: Global indices of exchange variables in model
    """
    ex_vars = []
    ex_var_inds_glob = []

    for i, v in enumerate(model.getVars()):
        if "exc" in v.VarName.lower():
            ex_vars.append(v.VarName)
            ex_var_inds_glob.append(i)

    ex_var_inds = {v: i for i, v in enumerate(ex_vars)}
    return ex_vars, ex_var_inds, ex_var_inds_glob


def get_integer_vars(
    model: "grb.Model",
) -> Tuple[List[str], Dict[str, int], List[int]]:
    """Identify integer and binary variables in a Gurobi model.

    Parameters
    ----------
    model : grb.Model
        The Gurobi model instance.

    Returns
    -------
    Tuple[List[str], Dict[str, int], List[int]]
        - int_vars: Names of integer/binary variables
        - int_var_inds: Map of variable name to local index
        - int_var_inds_glob: Global indices of integer/binary variables
    """
    int_vars = []
    int_var_inds_glob = []

    for i, v in enumerate(model.getVars()):
        if v.VType in ("I", "B", grb.GRB.INTEGER, grb.GRB.BINARY):
            int_vars.append(v.VarName)
            int_var_inds_glob.append(i)

    int_var_inds = {v: i for i, v in enumerate(int_vars)}
    return int_vars, int_var_inds, int_var_inds_glob


def sample_gap_fba(
    model_or_path: Union[str, "grb.Model"]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample an MILP/LP model by systematically knocking out exchange vars.

    Parameters
    ----------
    model_or_path : str or grb.Model
        File path to LP/MPS model or an existing Gurobi model object.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        - ex_inputs: (N_feasible, N_ex_vars) array of exchange flux values
        - int_inputs: (N_feasible, N_int_vars) array of integer/binary values
        - objectives: (N_feasible,) array of objective values
    """
    if not HAS_GUROBI:
        raise ImportError("gurobipy is required for Gap-FBA sampling.")

    if isinstance(model_or_path, str):
        model = grb.read(model_or_path)
    else:
        model = model_or_path.copy()

    model.setParam("OutputFlag", False)
    model_star = model.copy()

    ex_vars, ex_var_inds, _ = get_exchange_vars(model)
    int_vars, int_var_inds, _ = get_integer_vars(model)

    objs: List[float] = []
    ex_inputs_list: List[np.ndarray] = []
    int_inputs_list: List[np.ndarray] = []

    for v_name in ex_vars:
        var_obj = model_star.getVarByName(v_name)
        orig_ub = var_obj.getAttr("ub")
        orig_lb = var_obj.getAttr("lb")

        # Temporarily fix exchange variable to 0 (knockout)
        var_obj.setAttr("ub", 0.0)
        var_obj.setAttr("lb", 0.0)
        model_star.update()

        model_star.optimize()

        if model_star.status == grb.GRB.OPTIMAL:
            objs.append(model_star.getObjective().getValue())

            ex_row = np.zeros(len(ex_vars))
            for vp in ex_vars:
                ex_row[ex_var_inds[vp]] = model_star.getVarByName(vp).X
            ex_inputs_list.append(ex_row)

            int_row = np.zeros(len(int_vars))
            for vp in int_vars:
                int_row[int_var_inds[vp]] = model_star.getVarByName(vp).X
            int_inputs_list.append(int_row)

        # Restore original bounds
        var_obj.setAttr("ub", orig_ub)
        var_obj.setAttr("lb", orig_lb)
        model_star.update()

    if not ex_inputs_list:
        return (
            np.empty((0, len(ex_vars))),
            np.empty((0, len(int_vars))),
            np.empty((0,)),
        )

    return (
        np.array(ex_inputs_list),
        np.array(int_inputs_list),
        np.array(objs),
    )
