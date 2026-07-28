"""GapSPLIT sampling algorithm implementation for metabolic network models."""

import random
from typing import Tuple, Optional, Union
import numpy as np
import pandas as pd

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

from .fva import run_gurobi_fva


class GapSplitSampler:
    """GapSPLIT sampler for space-filling samples from MILP/LP models."""

    def __init__(
        self,
        model_path_or_obj: Union[str, "grb.Model", "cobra.Model"],
        lower_bounds: Optional[np.ndarray] = None,
        upper_bounds: Optional[np.ndarray] = None,
        random_seed: Optional[int] = None,
    ):
        """Initialize the GapSPLIT sampler.

        Parameters
        ----------
        model_path_or_obj : str, grb.Model, or cobra.Model
            The model to sample.
        lower_bounds : np.ndarray, optional
            Pre-computed lower bounds from FVA.
        upper_bounds : np.ndarray, optional
            Pre-computed upper bounds from FVA.
        random_seed : int, optional
            Seed for random number generator.
        """
        if random_seed is not None:
            np.random.seed(random_seed)
            random.seed(random_seed)

        if isinstance(model_path_or_obj, str):
            if not HAS_GUROBI:
                raise ImportError(
                    "gurobipy is required to load models from file path."
                )
            self.model = grb.read(model_path_or_obj)
            self.model.setParam("OutputFlag", False)
            self.backend = "gurobi"
        elif HAS_GUROBI and isinstance(model_path_or_obj, grb.Model):
            self.model = model_path_or_obj.copy()
            self.model.setParam("OutputFlag", False)
            self.backend = "gurobi"
        elif HAS_COBRA and isinstance(model_path_or_obj, cobra.Model):
            self.model = model_path_or_obj
            self.backend = "cobra"
        else:
            raise TypeError(
                f"Unsupported model type: {type(model_path_or_obj)}"
            )

        if self.backend == "gurobi":
            self.var_names = [v.VarName for v in self.model.getVars()]
            self.n_vars = len(self.var_names)
            if upper_bounds is None or lower_bounds is None:
                self.upper_bounds, self.lower_bounds = run_gurobi_fva(
                    self.model
                )
            else:
                self.upper_bounds, self.lower_bounds = (
                    upper_bounds,
                    lower_bounds,
                )
        else:
            self.var_names = [r.id for r in self.model.reactions]
            self.n_vars = len(self.var_names)
            if upper_bounds is None or lower_bounds is None:
                fva_df = cobra.flux_analysis.flux_variability_analysis(
                    self.model
                )
                self.upper_bounds = fva_df.maximum.to_numpy()
                self.lower_bounds = fva_df.minimum.to_numpy()
            else:
                self.upper_bounds, self.lower_bounds = (
                    upper_bounds,
                    lower_bounds,
                )

        self.ranges = np.maximum(self.upper_bounds - self.lower_bounds, 0.0)

    @staticmethod
    def compute_target(
        samples: np.ndarray,
        var_index: int,
        var_type: str,
        lower_bound: float,
        var_range: float,
    ) -> float:
        """Compute target point to split the maximum gap for a variable."""
        col_samples = samples[var_index]
        if var_type in ("C", "CONTINUOUS"):
            sorted_vals = np.sort(col_samples)
            gaps = sorted_vals[1:] - sorted_vals[:-1]
            if len(gaps) == 0:
                return lower_bound + var_range / 2.0
            max_gap_idx = np.argmax(gaps)
            return sorted_vals[max_gap_idx] + gaps[max_gap_idx] / 2.0
        else:
            min_val = int(np.floor(lower_bound))
            max_val = int(np.ceil(lower_bound + var_range))
            possible_vals = list(range(min_val, max_val + 1))
            if not possible_vals:
                return lower_bound

            best_val = possible_vals[0]
            min_count = np.sum(col_samples == best_val)
            for val in possible_vals[1:]:
                count = np.sum(col_samples == val)
                if count < min_count:
                    best_val = val
                    min_count = count
            return float(best_val)

    def sample_gurobi(
        self,
        n_points: int,
        n_secondary: int = 0,
        min_range: float = 1e-9,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Generate samples using direct Gurobi interface."""
        vars_list = self.model.getVars()
        obj_name = ""
        try:
            obj_name = self.model.getObjective().getVar(0).VarName
        except Exception:
            pass

        obj_ind = -1
        for i, v in enumerate(vars_list):
            if v.VarName == obj_name:
                obj_ind = i
                break

        square_ranges = np.square(np.maximum(self.ranges, 1e-6))
        samples = np.zeros((2, self.n_vars))
        samples[0] = self.upper_bounds
        samples[1] = self.lower_bounds

        unblocked = [
            (v, i)
            for i, (v, r) in enumerate(zip(vars_list, self.ranges))
            if r > min_range
        ]

        if not unblocked:
            raise ValueError(
                "No unblocked variables with range > min_range found."
            )

        pt_count = 2
        step_count = 0

        while pt_count < n_points:
            samples_t = samples.T
            rxn, ind = unblocked[step_count % len(unblocked)]
            v_type = rxn.VType
            target = self.compute_target(
                samples_t,
                ind,
                v_type,
                self.lower_bounds[ind],
                self.ranges[ind],
            )

            constr_added = False

            objective = grb.QuadExpr()

            if n_secondary > 0 or v_type in ("I", "B"):
                self.model.addLConstr(rxn, grb.GRB.EQUAL, target, "GapSPLIT")
                constr_added = True
            else:
                diff = rxn - target
                objective.add(diff * diff / square_ranges[ind])

            if n_secondary > 0 and len(unblocked) > 1:
                k_sec = min(n_secondary, len(unblocked))
                random_indices = random.sample(range(len(unblocked)), k_sec)
                for sec_key in random_indices:
                    if sec_key != obj_ind:
                        sec_rxn, sec_ind = unblocked[sec_key]
                        sec_target = self.compute_target(
                            samples_t,
                            sec_ind,
                            sec_rxn.VType,
                            self.lower_bounds[sec_ind],
                            self.ranges[sec_ind],
                        )
                        sec_diff = sec_rxn - sec_target
                        objective.add(
                            sec_diff * sec_diff / square_ranges[sec_ind]
                        )

            if obj_ind >= 0:
                obj_var = vars_list[obj_ind]
                obj_diff = obj_var - self.upper_bounds[obj_ind]
                objective.add(obj_diff * obj_diff / square_ranges[obj_ind])

            self.model.setObjective(objective, grb.GRB.MINIMIZE)
            self.model.update()
            self.model.optimize()

            samples = samples_t.T

            if self.model.status == grb.GRB.OPTIMAL:
                new_pt = np.array([v.x for v in vars_list])
                samples = np.vstack((samples, new_pt))
                pt_count += 1

            if constr_added:
                c = self.model.getConstrByName("GapSPLIT")
                if c is not None:
                    self.model.remove(c)

            step_count += 1

        # Separate exchange/objective dataframe and integer dataframe
        exc_indices = []
        exc_cols = []
        int_indices = []
        int_cols = []

        for i, v in enumerate(vars_list):
            vname = v.VarName
            if "exc" in vname.lower():
                exc_indices.append(i)
                exc_cols.append(vname)
            if v.VType in ("I", "B"):
                int_indices.append(i)
                int_cols.append(vname)

        if obj_ind >= 0 and obj_ind not in exc_indices:
            exc_indices.append(obj_ind)
            exc_cols.append(obj_name)

        df_exc = pd.DataFrame(samples[:, exc_indices], columns=exc_cols)
        df_int = pd.DataFrame(samples[:, int_indices], columns=int_cols)

        return df_exc, df_int


def sample_gapsplit(
    fname_or_model: Union[str, "grb.Model", "cobra.Model"],
    n_points: int,
    n_secondary: int = 0,
    random_seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience function to run GapSPLIT sampling.

    Parameters
    ----------
    fname_or_model : str, grb.Model, or cobra.Model
        Model or path to model file.
    n_points : int
        Number of samples to generate.
    n_secondary : int, default=0
        Number of secondary variables to target in each iteration.
    random_seed : int, optional
        Seed for reproducibility.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (exchange_and_objective_df, integer_df)
    """
    sampler = GapSplitSampler(fname_or_model, random_seed=random_seed)
    return sampler.sample_gurobi(n_points=n_points, n_secondary=n_secondary)
