"""
THBFS: Scalable Multi-View Multi-Label Feature Selection via
Tensor-Coupled Hypergraph-Bipartite Consensus.

Official Reference Implementation for:
    Pingting Hao, Shaoqi Zhang, and Huijie Zhang,
    "Scalable Multi-View Multi-Label Feature Selection via Tensor-Coupled
    Hypergraph-Bipartite Consensus,"
    Proceedings of the 34th ACM International Conference on Multimedia (MM '26), 2026.
    URL: https://dl.acm.org/doi/abs/10.1145/3767308.3835518

===============================================================================
REPRODUCIBILITY, SCOPE & USAGE NOTICE
===============================================================================
1. Scope of This Module:
   This file provides the main ALM/ADMM optimization routine of THBFS as a
   reference implementation. Dataset loading, feature discretization/scaling,
   cross-validation splits, hyperparameter grid search, and downstream
   multi-label classifiers (e.g., MLkNN) follow the experimental protocol
   described in the paper and should be configured separately per benchmark.

2. Expected Numerical Variance:
   Minor numerical differences across platforms are normal and expected due to:
   - Operating system, Python, NumPy, SciPy, and BLAS/LAPACK/FFT backends;
   - Anchor initialization / k-means randomness and train/test fold splits;
   - Dataset-specific hyperparameter settings (`m_rate`, `gamma`, `lam`,
     `beta`, `mu`) tuned according to the paper.

3. Submodule Dependency:
   This entry module invokes core operator and update-step routines located
   under `alg/util/`. Ensure the complete `alg/util/` package is present when
   running `THBFS` via `import alg.THBFS`.

4. Academic Research Use & Citation:
   This code is released solely for academic research and peer verification.
   If you use, adapt, or benchmark this code in your research, please cite the
   ACM Multimedia 2026 paper listed above.
===============================================================================
"""

import time
import warnings

import numpy as np
from numpy import linalg as LA

_UTIL_IMPORT_ERROR = None
try:
    from .util.core_ops.split_views import Split_Views
    from .util.core_ops.vda_bipartite import My_Bipartite_Con
    from .util.math_utils.projections import project_rows_to_simplex
    from .util.update_steps.check_convergence import check_convergence
    from .util.update_steps.obj import compute_augmented_objective
    from .util.update_steps.update_C import update_C
    from .util.update_steps.update_E import update_E
    from .util.update_steps.update_F import update_F_cg
    from .util.update_steps.update_G import update_G
    from .util.update_steps.update_H_L import build_H_and_laplacian
    from .util.update_steps.update_M import update_M
    from .util.update_steps.update_W import update_W_list
    from .util.update_steps.update_alpha import update_alpha
    from .util.update_steps.update_multipliers import update_multipliers
except ImportError as _exc:
    _UTIL_IMPORT_ERROR = _exc


def _validate_inputs(
    X, x_view, m_rate, Y, gamma, lam, beta, mu,
    max_iter, rho_init, rho_rate, rho_max,
):
    """Validate input arrays and hyperparameters before running THBFS."""
    X_arr = np.asarray(X, dtype=np.float64)
    Y_arr = np.asarray(Y, dtype=np.float64)

    if X_arr.ndim != 2:
        raise ValueError(f"`X` must be a 2D array (n_samples, total_features), got shape {X_arr.shape}.")
    if Y_arr.ndim != 2:
        raise ValueError(f"`Y` must be a 2D array (n_samples, n_labels), got shape {Y_arr.shape}.")
    if X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError(f"`X` must be non-empty, got shape {X_arr.shape}.")
    if Y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError(
            f"Sample count mismatch: `X` has {X_arr.shape[0]} rows while `Y` has {Y_arr.shape[0]} rows."
        )
    if Y_arr.shape[1] == 0:
        raise ValueError("`Y` must contain at least one label column.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("`X` contains NaN or Inf values. Please clean inputs before calling THBFS.")
    if not np.all(np.isfinite(Y_arr)):
        raise ValueError("`Y` contains NaN or Inf values. Please clean inputs before calling THBFS.")

    view_dims = [int(d) for d in np.asarray(x_view).ravel()]
    if not view_dims or any(d <= 0 for d in view_dims):
        raise ValueError(f"`x_view` must contain positive view feature counts, got {view_dims}.")
    if sum(view_dims) != X_arr.shape[1]:
        raise ValueError(
            f"Sum of `x_view` ({sum(view_dims)}) does not match `X.shape[1]` ({X_arr.shape[1]})."
        )

    if not (0.0 < float(m_rate) <= 1.0):
        raise ValueError(f"`m_rate` must be in (0, 1], got {m_rate}.")
    n_samples = X_arr.shape[0]
    m_anchors = int(n_samples * float(m_rate))
    if m_anchors < 1:
        raise ValueError(
            f"Computed anchor count `int(n * m_rate)` is {m_anchors} (< 1) for n={n_samples}, m_rate={m_rate}."
        )

    for name, val in (("gamma", gamma), ("lam", lam), ("beta", beta), ("mu", mu)):
        if float(val) < 0.0 or not np.isfinite(float(val)):
            raise ValueError(f"Hyperparameter `{name}` must be finite and non-negative, got {val}.")

    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError(f"`max_iter` must be an integer >= 1, got {max_iter}.")
    if rho_init <= 0.0 or rho_max < rho_init or rho_rate < 1.0:
        raise ValueError(
            f"Invalid penalty schedule: require 0 < rho_init <= rho_max and rho_rate >= 1.0 "
            f"(got rho_init={rho_init}, rho_max={rho_max}, rho_rate={rho_rate})."
        )

    return X_arr, Y_arr, m_anchors


def THBFS(
    X,
    x_view,
    m_rate,
    Y,
    dataset,
    gamma,
    lam,
    beta,
    mu,
    max_iter=500,
    rho_init=1e-2,
    rho_rate=1.2,
    rho_max=1e4,
    seed=None,
    record_obj=False,
):
    """
    Tensor-Coupled Hypergraph-Bipartite Consensus Feature Selection (THBFS).

    Args:
        X (np.ndarray): Concatenated multi-view feature matrix of shape (n_samples, total_features).
        x_view (array-like): Feature dimensions per view [d_1, ..., d_V], summing to total_features.
        m_rate (float): Anchor ratio in (0, 1]; number of anchors is `int(n_samples * m_rate)`.
        Y (np.ndarray): Multi-label matrix of shape (n_samples, n_labels).
        dataset (str): Dataset name stored in the returned record.
        gamma (float): Regularization parameter for view-specific error E^(v).
        lam (float): Regularization parameter for hypergraph-bipartite smoothness.
        beta (float): Regularization parameter for low-rank tensor consensus G.
        mu (float): Regularization parameter for feature projection fitting.
        max_iter (int): Maximum ALM/ADMM iterations (default: 500).
        rho_init (float): Initial penalty parameter (default: 1e-2).
        rho_rate (float): Penalty growth factor >= 1.0 (default: 1.2).
        rho_max (float): Maximum penalty parameter (default: 1e4).
        seed (int or None): Optional NumPy random seed for reproducible anchor construction.
        record_obj (bool): Whether to record augmented objective values per iteration (default: False).

    Returns:
        tuple:
            - record (dict): Experiment metadata and feature ranking (`'method'`, `'dataset'`,
              `'running_time'`, `'selected_num'`, `'param'`, `'idx'`, and optional `'obj_history'`).
            - iter_count (int): Total number of executed ALM/ADMM iterations.
    """
    if _UTIL_IMPORT_ERROR is not None:
        raise ImportError(
            "THBFS requires its helper subpackage `alg/util/` (core_ops, math_utils, update_steps), "
            f"which could not be imported: {_UTIL_IMPORT_ERROR}. "
            "Please import via `import alg.THBFS` with the complete `alg/util/` package available."
        ) from _UTIL_IMPORT_ERROR

    X_arr, Y_arr, m = _validate_inputs(
        X, x_view, m_rate, Y, gamma, lam, beta, mu,
        max_iter, rho_init, rho_rate, rho_max,
    )

    if seed is not None:
        np.random.seed(int(seed))

    time_start = time.time()

    # --- Initialization ---
    n_labels = Y_arr.shape[1]
    X_list, W_list, V, n = Split_Views(X_arr, x_view, n_labels)
    A, B_list = My_Bipartite_Con(X_list, m)

    Xh_list = [np.vstack([X_list[v], A[v]]) for v in range(V)]
    Y_ext = np.vstack([Y_arr, np.zeros((m, n_labels), dtype=np.float64)])
    n_total = n + m

    labeled_mask = np.any(Y_ext != 0, axis=1)
    U = np.diag(labeled_mask.astype(np.float64))

    alpha = np.ones(V, dtype=np.float64) / V
    M_init = np.mean(B_list, axis=0)
    M = project_rows_to_simplex(M_init)

    C_list = [B_v.copy() for B_v in B_list]
    E_list = [np.zeros_like(B_v, dtype=np.float64) for B_v in B_list]
    R = np.zeros((n, m, V), dtype=np.float64)
    T = np.zeros((n, m, V), dtype=np.float64)

    rho = float(rho_init)
    obj_history = []
    iter_count = 0
    converged = False

    # --- ALM / ADMM Alternating Optimization ---
    while iter_count < max_iter:
        # 1. Update low-rank consensus tensor G
        G = update_G(C_list, R, rho, beta)
        # 2. Update view-specific consensus bipartite graphs C^(v)
        C_list = update_C(C_list, B_list, E_list, M, alpha, R, G, T, rho)
        # 3. Update view-specific sparse error matrices E^(v)
        E_list = update_E(B_list, C_list, T, rho, gamma)
        # 4. Update global consensus matrix M and hypergraph-bipartite Laplacian L_H
        M = update_M(C_list, alpha)
        _, L_H = build_H_and_laplacian(M)
        # 5. Update joint pseudo-label matrix F via CG
        F = update_F_cg(U, Y_ext, L_H, alpha, Xh_list, W_list, lam, mu)
        # 6. Update view-specific feature weight matrices W^(v)
        W_list = update_W_list(Xh_list, F, W_list)
        # 7. Update adaptive view weights alpha
        alpha = update_alpha(C_list, M)
        # 8. Update dual multipliers and penalty parameter
        R, T = update_multipliers(R, T, C_list, G, B_list, E_list, rho)
        rho = min(rho * rho_rate, rho_max)

        # Convergence check
        converged, _ = check_convergence(C_list, E_list, B_list, G)
        if record_obj:
            obj_val = compute_augmented_objective(
                C_list, E_list, W_list,
                M, F, alpha,
                Xh_list, U, Y_ext,
                L_H,
                beta, gamma, lam, mu,
                G, R, B_list, T, rho,
            )
            obj_history.append(float(obj_val))

        iter_count += 1
        if iter_count > 2 and converged:
            break

    if not converged and iter_count >= max_iter:
        warnings.warn(f"THBFS reached max_iter={max_iter} without meeting convergence tolerance.")

    running_time = time.time() - time_start
    W_concat = np.concatenate(W_list, axis=0)
    feature_scores = LA.norm(W_concat, ord=2, axis=1)
    if not np.all(np.isfinite(feature_scores)):
        warnings.warn("Non-finite feature scores detected; replacing with zero for ranking stability.")
        feature_scores = np.nan_to_num(feature_scores, nan=0.0, posinf=0.0, neginf=0.0)
    f_idx = np.argsort(-feature_scores)

    param = {
        "m_rate": float(m_rate),
        "gamma": float(gamma),
        "lam": float(lam),
        "beta": float(beta),
        "mu": float(mu),
    }
    record = {
        "method": "THBFS",
        "dataset": dataset,
        "running_time": running_time,
        "selected_num": None,
        "param": param,
        "idx": f_idx.tolist(),
    }
    if record_obj:
        record["obj_history"] = obj_history

    return record, iter_count
