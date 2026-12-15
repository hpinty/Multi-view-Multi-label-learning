"""
AHATE: Adaptive Hypergraph-Induced Dual-Structure Tensor Embedding
for Multi-View Image Representation Learning.

Official Reference Implementation for:
    Pingting Hao, Huijie Zhang, Yongshan Zhang, Jiaxu Cui, and Witold Pedrycz,
    "Adaptive Hypergraph-Induced Dual-Structure Tensor Embedding for Multi-View
    Image Representation Learning,"
    IEEE Transactions on Image Processing, vol. 35, pp. 10404-10416, 2026.
    URL: https://ieeexplore.ieee.org/abstract/document/11715972/

===============================================================================
REPRODUCIBILITY, SCOPE & USAGE NOTICE
===============================================================================
1. Scope of This Module:
   This file provides the core optimization algorithm of AHATE as a standalone
   reference implementation. Dataset loading, feature discretization/scaling,
   cross-validation splits, hyperparameter grid search, and downstream
   multi-label classifiers (e.g., MLkNN) follow the experimental protocol
   described in the paper and should be configured separately per benchmark.

2. Expected Numerical Variance:
   Minor numerical differences across platforms are normal and expected due to:
   - Operating system, Python, NumPy, SciPy, and BLAS/LAPACK/FFT backends;
   - Random seeds, train/test fold partitioning, and tie-breaking in kNN graphs
     or SVD singular vectors with identical singular values;
   - Optional dependency availability (`scikit-feature` vs. the built-in
     heat-kernel kNN graph Laplacian fallback);
   - Dataset-specific hyperparameter settings (`lambda1`, `lambda2`, `k_dim`,
     `k_neigh`, `P_solver`, `W_solver_type`) tuned according to the paper.

3. Academic Research Use & Citation:
   This code is released solely for academic research and peer verification.
   If you use, adapt, or benchmark this code in your research, please cite the
   IEEE Transactions on Image Processing (2026) paper listed above.
===============================================================================
"""

import inspect
import time
import warnings

import numpy as np
from numpy.fft import fft, ifft
from numpy.linalg import norm, pinv, svd
from scipy.linalg import solve as scipy_solve
from scipy.sparse import csgraph, csr_matrix, diags, issparse
from scipy.sparse.linalg import LinearOperator, cg, svds
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import normalize

# Optional dependency: scikit-feature (falls back to built-in heat-kernel kNN Laplacian)
try:
    from skfeature.utility.construct_W import construct_W
    SKFEATURE_AVAILABLE = True
except ImportError:
    SKFEATURE_AVAILABLE = False

EPS = 1e-10
_CG_USES_RTOL = "rtol" in inspect.signature(cg).parameters


# -----------------------------------------------------------------------------
# 1. Input Validation & Data Preparation
# -----------------------------------------------------------------------------

def _split_concatenated_views(X, split):
    """Split concatenated feature matrix X (n_samples, total_dim) into list of (d_v, n_samples)."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"`X` must be a 2D array (n_samples, total_features), got shape {X_arr.shape}.")

    split_dims = [int(v) for v in np.asarray(split).ravel()]
    if not split_dims or any(d <= 0 for d in split_dims):
        raise ValueError(f"`split` must contain positive view feature counts, got {split_dims}.")
    if sum(split_dims) != X_arr.shape[1]:
        raise ValueError(
            f"Sum of `split` ({sum(split_dims)}) does not match `X.shape[1]` ({X_arr.shape[1]})."
        )

    views = []
    offset = 0
    for dim in split_dims:
        views.append(X_arr[:, offset:offset + dim].T.copy())
        offset += dim
    return views


def _validate_and_parse_inputs(paras):
    """Validate input dictionary and return standardized (X_list, Y)."""
    if not isinstance(paras, dict):
        raise TypeError(f"`paras` must be a dict, got {type(paras).__name__}.")
    if "Y" not in paras:
        raise KeyError("`paras` must contain label matrix `'Y'` with shape (n_samples, n_labels).")

    Y = np.asarray(paras["Y"], dtype=np.float64)
    if Y.ndim != 2:
        raise ValueError(f"`Y` must be a 2D array (n_samples, n_labels), got shape {Y.shape}.")
    if not np.all(np.isfinite(Y)):
        raise ValueError("`Y` contains NaN or Inf values. Please clean inputs before calling AHATE.")

    n_samples = Y.shape[0]

    if "X_list" in paras and paras["X_list"] is not None:
        raw_views = paras["X_list"]
        if not isinstance(raw_views, (list, tuple)) or len(raw_views) == 0:
            raise ValueError("`paras['X_list']` must be a non-empty list/tuple of 2D view arrays.")
        X_list = []
        for idx, view in enumerate(raw_views):
            X_v = np.asarray(view, dtype=np.float64)
            if X_v.ndim != 2:
                raise ValueError(f"View {idx} must be 2D (d_v, n_samples), got shape {X_v.shape}.")
            if X_v.shape[1] != n_samples:
                raise ValueError(
                    f"View {idx} has shape {X_v.shape}, expected n_samples={n_samples} on axis 1 "
                    "(each view in `X_list` should have shape (d_v, n_samples))."
                )
            if not np.all(np.isfinite(X_v)):
                raise ValueError(f"View {idx} contains NaN or Inf values.")
            X_list.append(X_v.copy())
    elif "X" in paras and "split" in paras:
        X_list = _split_concatenated_views(paras["X"], paras["split"])
        if X_list[0].shape[1] != n_samples:
            raise ValueError(
                f"Sample count mismatch: `X` has {X_list[0].shape[1]} rows while `Y` has {n_samples} rows."
            )
    else:
        raise KeyError(
            "`paras` must provide either `'X_list'` (list of (d_v, n_samples) arrays) "
            "or both `'X'` (n_samples, total_dim) and `'split'` (view dimensions)."
        )

    return X_list, Y


def _validate_hyperparameters(
    lambda1, lambda2, k_dim, max_iter, tol, rho_init, rho_max, rho_rate,
    k_neigh, pagerank_d, P_solver, eta_P, P_grad_steps, W_solver_type,
    cg_max_iter, cg_tol,
):
    """Validate algorithm hyperparameters to fail fast on invalid configurations."""
    if lambda1 < 0 or lambda2 < 0:
        raise ValueError(f"`lambda1` ({lambda1}) and `lambda2` ({lambda2}) must be non-negative.")
    if not isinstance(k_dim, (int, np.integer)) or k_dim <= 0:
        raise ValueError(f"`k_dim` must be a positive integer, got {k_dim}.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter <= 0:
        raise ValueError(f"`max_iter` must be a positive integer, got {max_iter}.")
    if tol < 0:
        raise ValueError(f"`tol` must be non-negative, got {tol}.")
    if rho_init <= 0 or rho_max < rho_init or rho_rate < 1.0:
        raise ValueError(
            f"Invalid penalty schedule: require 0 < rho_init <= rho_max and rho_rate >= 1.0 "
            f"(got rho_init={rho_init}, rho_max={rho_max}, rho_rate={rho_rate})."
        )
    if not isinstance(k_neigh, (int, np.integer)) or k_neigh < 1:
        raise ValueError(f"`k_neigh` must be an integer >= 1, got {k_neigh}.")
    if not (0.0 < pagerank_d < 1.0):
        raise ValueError(f"`pagerank_d` must be in (0, 1), got {pagerank_d}.")
    if P_solver not in ("simple", "gradient"):
        raise ValueError(f"`P_solver` must be 'simple' or 'gradient', got {P_solver!r}.")
    if P_solver == "gradient" and (eta_P <= 0 or P_grad_steps < 1):
        raise ValueError(
            f"When P_solver='gradient', require eta_P > 0 and P_grad_steps >= 1 "
            f"(got eta_P={eta_P}, P_grad_steps={P_grad_steps})."
        )
    if W_solver_type not in ("approx", "cg"):
        raise ValueError(f"`W_solver_type` must be 'approx' or 'cg', got {W_solver_type!r}.")
    if W_solver_type == "cg" and (cg_max_iter < 1 or cg_tol <= 0):
        raise ValueError(
            f"When W_solver_type='cg', require cg_max_iter >= 1 and cg_tol > 0 "
            f"(got cg_max_iter={cg_max_iter}, cg_tol={cg_tol})."
        )


# -----------------------------------------------------------------------------
# 2. Graph and Hypergraph Construction
# -----------------------------------------------------------------------------

def calculate_euclidean_distances_block(X_T, block_size=1000):
    """Compute pairwise squared Euclidean distances in memory-safe blocks."""
    n_samples = X_T.shape[0]
    dtype_pref = np.float32 if n_samples * n_samples * 4 < 2e9 else np.float64
    X_work = X_T.astype(dtype_pref, copy=False)
    D_sq = np.zeros((n_samples, n_samples), dtype=dtype_pref)
    for i in range(0, n_samples, block_size):
        end_i = min(i + block_size, n_samples)
        aa = np.sum(X_work[i:end_i, :] ** 2, axis=1, keepdims=True)
        for j in range(0, n_samples, block_size):
            end_j = min(j + block_size, n_samples)
            bb = np.sum(X_work[j:end_j, :] ** 2, axis=1, keepdims=True).T
            ab = X_work[i:end_i, :] @ X_work[j:end_j, :].T
            D_sq[i:end_i, j:end_j] = np.maximum(aa + bb - 2.0 * ab, 0.0)
    return D_sq


def build_feature_graph_laplacian_custom(
    X_v_view, k=5, weight_mode="heat_kernel", t=None, symmetrize=True
):
    """Construct view-specific sample graph Laplacian Q_v using kNN affinity."""
    n_samples = X_v_view.shape[1]
    if n_samples <= 1:
        return np.zeros((n_samples, n_samples), dtype=np.float64)

    k_eff = min(k, n_samples - 1)
    if k_eff <= 0:
        return np.zeros((n_samples, n_samples), dtype=np.float64)

    X_v_T = X_v_view.T
    try:
        D_sq = calculate_euclidean_distances_block(X_v_T)
        indices = np.argsort(D_sq, axis=1)[:, :k_eff + 1]
        distances_sq_knn = np.take_along_axis(D_sq, indices, axis=1)

        if weight_mode == "heat_kernel":
            if t is None or t <= 0:
                valid_dists = np.sqrt(np.maximum(distances_sq_knn[:, 1:], 0.0))
                t_val = float(np.mean(valid_dists)) if valid_dists.size > 0 else 1.0
                if t_val < 1e-6:
                    t_val = 1.0
            else:
                t_val = float(t)
            weights = np.exp(np.clip(-distances_sq_knn / (2.0 * t_val ** 2 + EPS), -50.0, 0.0))
        elif weight_mode == "connectivity":
            weights = np.ones_like(distances_sq_knn, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported weight_mode: {weight_mode!r}")

        rows = np.arange(n_samples).repeat(k_eff + 1)
        cols = indices.ravel()
        vals = weights.ravel().astype(np.float64)
        valid_mask = (rows < n_samples) & (cols < n_samples)
        W_feat_sparse = csr_matrix(
            (vals[valid_mask], (rows[valid_mask], cols[valid_mask])),
            shape=(n_samples, n_samples),
        )
        W_feat_v = W_feat_sparse.maximum(W_feat_sparse.T) if symmetrize else W_feat_sparse
        W_feat_v = W_feat_v.tolil()
        W_feat_v.setdiag(0.0)
        W_feat_v = W_feat_v.tocsr()
        W_feat_v.eliminate_zeros()
        Q_v = csgraph.laplacian(W_feat_v, normed=False).toarray()
    except Exception as exc:
        warnings.warn(f"Custom graph Laplacian construction failed ({exc}); falling back to zero matrix.")
        Q_v = np.zeros((n_samples, n_samples), dtype=np.float64)
    return Q_v


def build_instance_hypergraph_laplacian(Y):
    """Construct unnormalized instance hypergraph Laplacian L_inst from label incidence matrix Y."""
    n_samples, n_labels = Y.shape
    if n_samples == 0 or n_labels == 0:
        return np.zeros((n_samples, n_samples), dtype=np.float64)

    Y_bin = (Y > 0).astype(np.float64)
    H_inst = csr_matrix(Y_bin.T)  # (n_labels, n_samples)
    dv = np.asarray(H_inst.sum(axis=0)).ravel()
    de = np.asarray(H_inst.sum(axis=1)).ravel()
    Dv = diags(dv)
    De_inv = diags(1.0 / (de + EPS))
    L_inst_sparse = Dv - H_inst.T @ De_inv @ H_inst
    return L_inst_sparse.toarray()


# -----------------------------------------------------------------------------
# 3. Hypergraph PageRank & Adaptive Interaction Weight Matrix S_hyper
# -----------------------------------------------------------------------------

def calculate_hypergraph_pagerank(Y, d=0.85, max_iter=100, tol=1e-6):
    """Compute instance PageRank centrality scores over the label-induced hypergraph."""
    n_samples, n_labels = Y.shape
    if n_samples == 0:
        return np.zeros((0, 1), dtype=np.float64)
    if n_labels == 0:
        return np.ones((n_samples, 1), dtype=np.float64) / n_samples

    Y_bin = (Y > 0).astype(np.float64)
    H_inst = csr_matrix(Y_bin.T)
    dv = np.asarray(H_inst.sum(axis=0)).ravel()
    de = np.asarray(H_inst.sum(axis=1)).ravel()
    Dv_inv = diags(1.0 / (dv + EPS))
    De_inv = diags(1.0 / (de + EPS))

    try:
        P_inst_T = H_inst.T @ De_inv @ H_inst @ Dv_inv
        if not issparse(P_inst_T):
            P_inst_T = csr_matrix(P_inst_T)
    except Exception as exc:
        warnings.warn(f"Hypergraph transition matrix failed ({exc}); using uniform centrality.")
        return np.ones((n_samples, 1), dtype=np.float64) / n_samples

    pi = np.ones((n_samples, 1), dtype=np.float64) / n_samples
    v_restart = pi.copy()
    for _ in range(max_iter):
        pi_last = pi
        pi = (1.0 - d) * v_restart + d * (P_inst_T @ pi_last)
        if norm(pi - pi_last, 1) < tol:
            break

    total = float(np.sum(pi))
    return pi / (total + EPS) if total > EPS else v_restart


def calculate_S_hyper_pagerank(Y, pagerank_scores):
    """Compute normalized adaptive hypergraph weighting matrix S_hyper (n_samples, n_labels)."""
    if Y.shape[0] == 0:
        return np.zeros((0, Y.shape[1]), dtype=np.float64)

    I_label = np.sum(Y > 0, axis=0, keepdims=True).astype(np.float64) + EPS
    S_hyper = pagerank_scores * I_label
    max_val = float(np.max(S_hyper))
    return S_hyper / (max_val + EPS) if max_val > EPS else S_hyper


# -----------------------------------------------------------------------------
# 4. Proximal Operators (TNN via t-SVT & L2,1 Row-Sparsity)
# -----------------------------------------------------------------------------

def prox_tnn_fft(tensor_Y, rho):
    """Tensor Nuclear Norm (TNN) proximal operator via Fourier-domain t-SVT."""
    if tensor_Y.ndim != 3:
        raise ValueError(f"Expected 3D tensor for prox_tnn_fft, got shape {tensor_Y.shape}.")
    n1, n2, n3 = tensor_Y.shape
    if n1 * n2 * n3 == 0:
        return np.zeros_like(tensor_Y, dtype=np.float64), 0.0

    X_hat = np.zeros_like(tensor_Y, dtype=np.complex128)
    try:
        Y_fft = fft(tensor_Y, axis=2)
    except MemoryError:
        warnings.warn("MemoryError during FFT in prox_tnn_fft; returning input tensor.")
        return tensor_Y.copy(), 0.0

    tnn_sum = 0.0

    # Slice k = 0 (DC component)
    try:
        U, S, Vh = svd(Y_fft[:, :, 0], full_matrices=False)
        S_thresh = np.maximum(S - rho, 0.0)
        tnn_sum += float(np.sum(S_thresh))
        X_hat[:, :, 0] = (U * S_thresh) @ Vh
    except np.linalg.LinAlgError:
        warnings.warn("SVD failed on FFT slice 0; setting slice to zero.")
        X_hat[:, :, 0] = 0.0

    # Conjugate-symmetric slices k = 1 .. floor(n3 / 2)
    half_n3 = n3 // 2
    for k in range(1, half_n3 + 1):
        has_conj = (k * 2 != n3)
        try:
            U, S, Vh = svd(Y_fft[:, :, k], full_matrices=False)
            S_thresh = np.maximum(S - rho, 0.0)
            slice_val = float(np.sum(S_thresh))
            tnn_sum += (2.0 * slice_val) if has_conj else slice_val
            X_slice = (U * S_thresh) @ Vh
            X_hat[:, :, k] = X_slice
            if has_conj:
                X_hat[:, :, n3 - k] = np.conjugate(X_slice)
        except np.linalg.LinAlgError:
            warnings.warn(f"SVD failed on FFT slice {k}; setting slice to zero.")
            X_hat[:, :, k] = 0.0
            if has_conj:
                X_hat[:, :, n3 - k] = 0.0
        except MemoryError:
            warnings.warn(f"MemoryError during SVD on FFT slice {k}; keeping original slice.")
            X_hat[:, :, k] = Y_fft[:, :, k]
            if has_conj:
                X_hat[:, :, n3 - k] = Y_fft[:, :, n3 - k]

    try:
        X_ifft = ifft(X_hat, axis=2)
        return np.real(X_ifft), tnn_sum / n3
    except MemoryError:
        warnings.warn("MemoryError during IFFT in prox_tnn_fft; returning input tensor.")
        return tensor_Y.copy(), 0.0


def prox_l21(matrix_W, rho):
    """Proximal operator for row-sparse L2,1 norm."""
    if matrix_W.size == 0:
        return np.zeros_like(matrix_W, dtype=np.float64)

    row_norms = norm(matrix_W, ord=2, axis=1)
    shrink = np.zeros_like(row_norms)
    non_zero = row_norms > EPS
    if np.any(non_zero):
        shrink[non_zero] = np.maximum(0.0, 1.0 - rho / row_norms[non_zero])
    return matrix_W * np.nan_to_num(shrink[:, np.newaxis])


# -----------------------------------------------------------------------------
# 5. Dual-Structure Representation Tensor (DSRT) Construction
# -----------------------------------------------------------------------------

def build_dsrt_tensor(Z_tensor, Q_list, L_inst):
    """Construct the Dual-Structure Representation Tensor S_dual of shape (k, n, 2*V)."""
    k, n, V = Z_tensor.shape
    if n == 0:
        return np.zeros((k, 0, 2 * V), dtype=np.float64)
    if not isinstance(Q_list, list) or len(Q_list) != V:
        raise ValueError(f"`Q_list` must be a list of length {V}.")
    if L_inst.shape != (n, n):
        raise ValueError(f"`L_inst` shape {L_inst.shape} != ({n}, {n}).")

    Z_neighbor_list = []
    Z_hyper_list = []
    for v in range(V):
        Z_v = Z_tensor[:, :, v]
        Q_v = Q_list[v]
        if Q_v.shape != (n, n):
            raise ValueError(f"`Q_list[{v}]` shape {Q_v.shape} != ({n}, {n}).")
        Z_neighbor_list.append(Z_v @ Q_v)
        Z_hyper_list.append(Z_v @ L_inst)

    Z_neighbor_tensor = np.stack(Z_neighbor_list, axis=2)
    Z_hyper_tensor = np.stack(Z_hyper_list, axis=2)
    return np.concatenate((Z_neighbor_tensor, Z_hyper_tensor), axis=2)


# -----------------------------------------------------------------------------
# 6. Linear Operator & Solvers for Projection Matrix W
# -----------------------------------------------------------------------------

def apply_A_operator(W_vec, Pv_list, S_hyper_sq, w_v, mu3, k_dim, c_dim):
    """Apply linear operator A(W) + mu3 * W to vectorized W."""
    if k_dim * c_dim == 0:
        return np.zeros_like(W_vec)

    W = W_vec.reshape((k_dim, c_dim))
    AW = np.zeros_like(W)
    for v, P_v in enumerate(Pv_list):
        if P_v.size == 0 or S_hyper_sq.size == 0:
            continue
        weighted_pred = S_hyper_sq * (P_v @ W)
        AW += (2.0 * w_v[v]) * (P_v.T @ weighted_pred)
    return (AW + mu3 * W).ravel()


def solve_W_approx_direct(W_old, Pv_list, Y, S_hyper_sq, w_v, mu3, W_target, k_dim, n_labels):
    """Fast closed-form approximation for W (replaces element-wise S_hyper weighting with scalar mean)."""
    mean_weight = float(np.mean(S_hyper_sq)) if S_hyper_sq.size > 0 else 1.0
    lhs_W = np.zeros((k_dim, k_dim), dtype=np.float64)
    rhs_W = mu3 * W_target
    for v, P_v in enumerate(Pv_list):
        if P_v.size == 0:
            continue
        coeff = 2.0 * w_v[v] * mean_weight
        lhs_W += coeff * (P_v.T @ P_v)
        rhs_W = rhs_W + coeff * (P_v.T @ Y)
    lhs_W += mu3 * np.eye(k_dim)

    try:
        W = scipy_solve(lhs_W, rhs_W, assume_a="pos")
        if not np.all(np.isfinite(W)):
            raise np.linalg.LinAlgError("Non-finite solution in W direct solve.")
    except np.linalg.LinAlgError:
        try:
            W = pinv(lhs_W) @ rhs_W
            if not np.all(np.isfinite(W)):
                W = W_old
        except Exception:
            W = W_old
    return W


def solve_W_conjugate_gradient(
    W_old, Pv_list, Y, S_hyper_sq, w_v, mu3, W_target, k_dim, n_labels,
    cg_max_iter=50, cg_tol=1e-5,
):
    """Exact Conjugate Gradient (CG) solver for the S_hyper-weighted W subproblem."""
    if k_dim * n_labels == 0:
        return W_old

    dim_total = k_dim * n_labels
    A_op = LinearOperator(
        (dim_total, dim_total),
        matvec=lambda vec: apply_A_operator(vec, Pv_list, S_hyper_sq, w_v, mu3, k_dim, n_labels),
        dtype=np.float64,
    )

    B_matrix = mu3 * W_target.copy()
    weighted_Y = S_hyper_sq * Y
    for v, P_v in enumerate(Pv_list):
        if P_v.size == 0:
            continue
        B_matrix += (2.0 * w_v[v]) * (P_v.T @ weighted_Y)
    b_vec = B_matrix.ravel()

    cg_kwargs = {"x0": W_old.ravel(), "maxiter": cg_max_iter}
    if _CG_USES_RTOL:
        cg_kwargs["rtol"] = cg_tol
    else:
        cg_kwargs["tol"] = cg_tol

    try:
        W_vec_sol, info = cg(A_op, b_vec, **cg_kwargs)
        if info < 0:
            warnings.warn(f"CG illegal input or breakdown (info={info}); keeping previous W.")
            return W_old
        W = W_vec_sol.reshape((k_dim, n_labels))
        if not np.all(np.isfinite(W)):
            warnings.warn("Non-finite W encountered after CG; reverting to previous W.")
            return W_old
        return W
    except (ValueError, MemoryError) as exc:
        warnings.warn(f"CG solver failed ({exc}); keeping previous W.")
        return W_old


# -----------------------------------------------------------------------------
# 7. Main AHATE Optimization Framework
# -----------------------------------------------------------------------------

def AHATE(paras, seed=42, verbose=True):
    """
    Adaptive Hypergraph-Induced Dual-Structure Tensor Embedding (AHATE).

    Args:
        paras (dict): Input data and hyperparameters.
            Data (provide either 'X_list' OR ('X' and 'split')):
                - 'X_list': list of np.ndarray, each of shape (d_v, n_samples).
                - 'X': np.ndarray of shape (n_samples, sum(d_v)), optional.
                - 'split': array-like of view feature counts [d_1, ..., d_V], required if 'X' is used.
                - 'Y': np.ndarray of shape (n_samples, n_labels).
            Hyperparameters (all optional with sensible defaults):
                - 'lambda1' (float): L2,1 regularization weight (default: 0.1).
                - 'lambda2' (float): Dual-structure TNN weight (default: 0.01).
                - 'k_dim' (int): Target latent embedding dimension (default: 64).
                - 'max_iter' (int): Maximum ADMM iterations (default: 100).
                - 'tol' (float): Primal residual stopping threshold (default: 1e-4).
                - 'rho_init' (float): Initial ADMM penalty parameter (default: 1e-3).
                - 'rho_max' (float): Upper bound on penalty parameter (default: 1e10).
                - 'rho_rate' (float): Penalty growth factor >= 1.0 (default: 1.2).
                - 'k_neigh' (int): Number of neighbors for feature graphs (default: 5).
                - 'heat_t' (float or None): Heat kernel bandwidth (default: None, auto-estimated).
                - 'pagerank_d' (float): Damping factor in (0, 1) for hypergraph PageRank (default: 0.85).
                - 'P_solver' (str): 'simple' or 'gradient' (default: 'simple').
                - 'eta_P' (float): Gradient step size when P_solver='gradient' (default: 1e-4).
                - 'P_grad_steps' (int): Inner gradient steps when P_solver='gradient' (default: 1).
                - 'W_solver_type' (str): 'cg' (exact) or 'approx' (fast direct) (default: 'cg').
                - 'cg_max_iter' (int): Max CG iterations (default: 50).
                - 'cg_tol' (float): Relative tolerance for CG (default: 1e-5).
                - 'precomputed_dicts' (list or None): Optional precomputed view dictionaries D_list.
                - 'seed' (int): Optional random seed overriding the `seed` argument.
        seed (int): Random seed for deterministic initialization (default: 42).
        verbose (bool): Whether to print optimization progress logs (default: True).

    Returns:
        dict:
            - 'W': np.ndarray (k_dim, n_labels) learned projection matrix.
            - 'Z_tensor': np.ndarray (k_dim, n_samples, V) multi-view latent representations.
            - 'D_list': list of np.ndarray (d_v, k_dim) view-specific bases.
            - 'view_weights': np.ndarray (V,) adaptive view weights.
            - 'feature_scores': np.ndarray (k_dim,) L2-norm importance scores of latent dimensions.
            - 'ranked_indices': np.ndarray (k_dim,) descending rank indices of latent dimensions.
            - 'obj_history': list[float] objective value history per iteration.
            - 'time': float total ADMM optimization wall-clock time (seconds).
            - 'iterations': int number of completed ADMM iterations.
    """
    X_list, Y = _validate_and_parse_inputs(paras)

    lambda1 = float(paras.get("lambda1", 0.1))
    lambda2 = float(paras.get("lambda2", 0.01))
    k_dim = int(paras.get("k_dim", 64))
    max_iter = int(paras.get("max_iter", 100))
    tol = float(paras.get("tol", 1e-4))
    rho_init = float(paras.get("rho_init", 1e-3))
    rho_max = float(paras.get("rho_max", 1e10))
    rho_rate = float(paras.get("rho_rate", 1.2))
    k_neigh = int(paras.get("k_neigh", 5))
    heat_t = paras.get("heat_t", None)
    pagerank_d = float(paras.get("pagerank_d", 0.85))
    P_solver = paras.get("P_solver", "simple")
    eta_P = float(paras.get("eta_P", 1e-4))
    P_grad_steps = int(paras.get("P_grad_steps", 1))
    W_solver_type = paras.get("W_solver_type", "cg")
    cg_max_iter = int(paras.get("cg_max_iter", 50))
    cg_tol = float(paras.get("cg_tol", 1e-5))
    precomputed_dicts = paras.get("precomputed_dicts", None)
    effective_seed = int(paras.get("seed", seed))

    _validate_hyperparameters(
        lambda1, lambda2, k_dim, max_iter, tol, rho_init, rho_max, rho_rate,
        k_neigh, pagerank_d, P_solver, eta_P, P_grad_steps, W_solver_type,
        cg_max_iter, cg_tol,
    )

    rng = np.random.default_rng(effective_seed)

    if W_solver_type == "approx":
        W_solver_func = solve_W_approx_direct
    else:
        def W_solver_func(W_old, Pv_list, Y_mat, S_sq, w_vec, mu_val, W_tgt, k_eff, c_eff):
            return solve_W_conjugate_gradient(
                W_old, Pv_list, Y_mat, S_sq, w_vec, mu_val, W_tgt, k_eff, c_eff,
                cg_max_iter=cg_max_iter, cg_tol=cg_tol,
            )

    V = len(X_list)
    n_samples, n_labels = Y.shape
    if n_samples == 0 or n_labels == 0:
        warnings.warn("Empty input samples or labels; returning zeroed outputs.")
        return {
            "W": np.zeros((k_dim, n_labels), dtype=np.float64),
            "Z_tensor": np.zeros((k_dim, n_samples, V), dtype=np.float64),
            "D_list": [np.zeros((X_v.shape[0], k_dim), dtype=np.float64) for X_v in X_list],
            "view_weights": np.ones(V, dtype=np.float64) / V,
            "feature_scores": np.zeros(k_dim, dtype=np.float64),
            "ranked_indices": np.arange(k_dim),
            "obj_history": [],
            "time": 0.0,
            "iterations": 0,
        }

    dims = [X_v.shape[0] for X_v in X_list]
    if verbose:
        print(f"AHATE: {V} views, dims={dims}, N={n_samples}, C={n_labels}, target k_dim={k_dim}")

    # --- Pre-computation: View Dictionaries, Graphs, and Hypergraph Weights ---
    start_prec = time.time()
    if precomputed_dicts is None:
        D_list = []
        actual_k_dims = []
        for v in range(V):
            try:
                max_rank = min(dims[v], n_samples)
                k_eff_svd = max(1, min(k_dim, max_rank))
                use_svds = (k_eff_svd < max_rank - 1) and (dims[v] * n_samples > 1_000_000)
                if use_svds:
                    U, s, _ = svds(X_list[v], k=k_eff_svd)
                    order = np.argsort(-s)
                    U = U[:, order]
                else:
                    U, _, _ = svd(X_list[v], full_matrices=False)
                    U = U[:, :k_eff_svd]
                actual_k_dims.append(U.shape[1])
                D_list.append(U)
            except Exception as exc:
                warnings.warn(f"SVD initialization failed for view {v} ({exc}); using random basis.")
                D_rand = normalize(rng.standard_normal((dims[v], k_dim)), axis=0)
                actual_k_dims.append(k_dim)
                D_list.append(D_rand)

        k_dim_eff = min(k_dim, min(actual_k_dims))
        if k_dim_eff <= 0:
            raise ValueError("Effective `k_dim` must be positive.")
        if k_dim_eff != k_dim and verbose:
            print(f"Adjusted effective k_dim from {k_dim} to {k_dim_eff} based on view ranks.")
        k_dim = k_dim_eff
        D_list = [D[:, :k_dim] for D in D_list]
    else:
        if len(precomputed_dicts) != V:
            raise ValueError(f"`precomputed_dicts` must have length {V}, got {len(precomputed_dicts)}.")
        D_list = [np.asarray(D, dtype=np.float64) for D in precomputed_dicts]
        k_dim = D_list[0].shape[1]
        for v, D_v in enumerate(D_list):
            if D_v.shape != (dims[v], k_dim):
                raise ValueError(
                    f"`precomputed_dicts[{v}]` has shape {D_v.shape}, expected ({dims[v]}, {k_dim})."
                )

    Q_list = []
    k_eff_graph = min(k_neigh, max(1, n_samples - 1))
    for v in range(V):
        if SKFEATURE_AVAILABLE and n_samples > 1:
            options = {
                "Metric": "Euclidean",
                "NeighborMode": "KNN",
                "k": k_eff_graph,
                "WeightMode": "HeatKernel",
                "t": 1.0,
            }
            if heat_t is not None and heat_t > 0:
                options["t"] = float(heat_t)
            else:
                try:
                    dist_s = kneighbors_graph(X_list[v].T, n_neighbors=k_eff_graph, mode="distance")
                    if dist_s.nnz > 0:
                        options["t"] = max(1e-6, float(np.mean(dist_s.data)))
                except Exception:
                    pass
            try:
                Wf = construct_W(X_list[v].T, **options)
                Q_list.append(csgraph.laplacian(Wf, normed=False).toarray())
            except Exception as exc:
                warnings.warn(f"skfeature construct_W failed for view {v} ({exc}); using built-in Laplacian.")
                Q_list.append(build_feature_graph_laplacian_custom(X_list[v], k=k_neigh, t=heat_t))
        else:
            Q_list.append(build_feature_graph_laplacian_custom(X_list[v], k=k_neigh, t=heat_t))

    L_inst = build_instance_hypergraph_laplacian(Y)
    instance_pagerank = calculate_hypergraph_pagerank(Y, d=pagerank_d)
    S_hyper = calculate_S_hyper_pagerank(Y, instance_pagerank)
    S_hyper_sq = S_hyper ** 2
    if verbose:
        print(f"Pre-computation finished in {time.time() - start_prec:.2f}s.")

    # --- Variable Initialization ---
    Z_tensor = np.zeros((k_dim, n_samples, V), dtype=np.float64)
    for v in range(V):
        Z_tensor[:, :, v] = D_list[v].T @ X_list[v]

    w_v = np.ones(V, dtype=np.float64) / V
    try:
        Z_bar_T_init = sum(w_v[v] * Z_tensor[:, :, v].T for v in range(V))  # (n_samples, k_dim)
        lhs_init = Z_bar_T_init.T @ Z_bar_T_init + 1e-6 * np.eye(k_dim)
        rhs_init = Z_bar_T_init.T @ Y
        W = scipy_solve(lhs_init, rhs_init, assume_a="pos")
        if not np.all(np.isfinite(W)):
            raise ValueError("Non-finite initial W.")
    except Exception:
        W = rng.standard_normal((k_dim, n_labels)) * 0.1

    P_tensor = Z_tensor.copy()
    J_tensor = build_dsrt_tensor(P_tensor, Q_list, L_inst)
    M = W.copy()

    Lambda1_tensor = np.zeros_like(J_tensor)
    Lambda2_tensor = np.zeros_like(P_tensor)
    Lambda3 = np.zeros_like(M)
    mu1 = mu2 = mu3 = rho_init

    # Cache constant view terms
    DvT_Dv_list = [D_list[v].T @ D_list[v] for v in range(V)]
    DvT_Xv_list = [D_list[v].T @ X_list[v] for v in range(V)]

    obj_history = []
    iter_times = []
    completed_iters = 0

    # --- ADMM Main Loop ---
    for iter_count in range(max_iter):
        iter_start = time.time()
        W_old = W.copy()

        # 1. Update Z_v for each view
        eye_k = np.eye(k_dim, dtype=np.float64)
        for v in range(V):
            lhs_Z = DvT_Dv_list[v] + mu2 * eye_k
            rhs_Z = DvT_Xv_list[v] + mu2 * (P_tensor[:, :, v] - Lambda2_tensor[:, :, v] / mu2)
            try:
                Z_tensor[:, :, v] = scipy_solve(lhs_Z, rhs_Z, assume_a="pos")
            except np.linalg.LinAlgError:
                Z_tensor[:, :, v] = pinv(lhs_Z) @ rhs_Z

        # 2. Update W
        W_target = M - Lambda3 / mu3
        Pv_list = [Z_tensor[:, :, v].T for v in range(V)]  # Each has shape (n_samples, k_dim)
        try:
            W = W_solver_func(W_old, Pv_list, Y, S_hyper_sq, w_v, mu3, W_target, k_dim, n_labels)
        except Exception as exc:
            warnings.warn(f"W solver error at iter {iter_count + 1} ({exc}); keeping previous W.")
            W = W_old

        # 3. Update J (t-SVT proximal step on Dual-Structure Tensor)
        S_dual_P = build_dsrt_tensor(P_tensor, Q_list, L_inst)
        J_tensor, _ = prox_tnn_fft(S_dual_P + Lambda1_tensor / mu1, lambda2 / mu1)

        # 4. Update P
        if P_solver == "simple":
            P_tensor = Z_tensor + Lambda2_tensor / mu2
        else:
            P_temp = P_tensor.copy()
            target_Z = Z_tensor + Lambda2_tensor / mu2
            target_J = J_tensor - Lambda1_tensor / mu1
            for _ in range(P_grad_steps):
                grad_Z = mu2 * (P_temp - target_Z)
                S_dual_curr = build_dsrt_tensor(P_temp, Q_list, L_inst)
                Error_J = S_dual_curr - target_J
                Error_J_n = Error_J[:, :, :V]
                Error_J_h = Error_J[:, :, V:]
                grad_J = np.zeros_like(P_temp)
                for v in range(V):
                    grad_J[:, :, v] += mu1 * (Error_J_n[:, :, v] @ Q_list[v] + Error_J_h[:, :, v] @ L_inst)
                P_temp = P_temp - eta_P * (grad_Z + grad_J)
            P_tensor = P_temp

        # 5. Update M (L2,1 proximal step)
        M = prox_l21(W + Lambda3 / mu3, lambda1 / mu3)

        # 6. Update adaptive view weights w_v
        view_losses = np.zeros(V, dtype=np.float64)
        for v in range(V):
            pred_v = Z_tensor[:, :, v].T @ W
            err_weighted = S_hyper * (pred_v - Y)
            view_losses[v] = norm(err_weighted, "fro") ** 2
        inv_losses = 1.0 / (view_losses + EPS)
        w_v = inv_losses / (np.sum(inv_losses) + EPS)

        # 7. Update dual multipliers
        S_dual_new = build_dsrt_tensor(P_tensor, Q_list, L_inst)
        Lambda1_tensor += mu1 * (S_dual_new - J_tensor)
        Lambda2_tensor += mu2 * (Z_tensor - P_tensor)
        Lambda3 += mu3 * (W - M)

        # 8. Update penalty parameters
        mu1 = min(mu1 * rho_rate, rho_max)
        mu2 = min(mu2 * rho_rate, rho_max)
        mu3 = min(mu3 * rho_rate, rho_max)

        # Convergence diagnostics & objective monitoring
        prim_res1 = norm(S_dual_new - J_tensor) / (norm(S_dual_new) + EPS)
        prim_res2 = norm(Z_tensor - P_tensor) / (norm(Z_tensor) + EPS)
        prim_res3 = norm(W - M, "fro") / (norm(W, "fro") + EPS)
        stop_crit_primal = max(prim_res1, prim_res2, prim_res3) if iter_count > 0 else 1.0

        term_loss = float(np.sum(w_v * view_losses))
        term_recon = sum(
            0.5 * (norm(X_list[v] - D_list[v] @ Z_tensor[:, :, v], "fro") ** 2)
            for v in range(V)
        )
        term_l21 = lambda1 * float(np.sum(norm(W, ord=2, axis=1)))
        _, tnn_val_curr = prox_tnn_fft(S_dual_new, 0.0)
        obj_current = term_loss + term_recon + term_l21 + lambda2 * tnn_val_curr
        if not np.isfinite(obj_current):
            obj_current = np.inf
        obj_history.append(obj_current)

        iter_times.append(time.time() - iter_start)
        completed_iters = iter_count + 1

        if verbose:
            print(
                f"Iter {completed_iters:3d}/{max_iter} | Obj: {obj_current:.4e} | "
                f"MaxRes: {stop_crit_primal:.3e} | Weights: {np.round(w_v, 3)} | "
                f"Time: {iter_times[-1]:.2f}s"
            )

        if iter_count > 5 and stop_crit_primal < tol:
            if verbose:
                print(f"Converged at iteration {completed_iters}.")
            break

    if completed_iters == max_iter and verbose:
        print(f"Reached max_iter ({max_iter}).")

    feature_scores = norm(W, ord=2, axis=1)
    ranked_indices = np.argsort(-feature_scores)
    total_time = float(sum(iter_times))

    return {
        "W": W,
        "Z_tensor": Z_tensor,
        "D_list": D_list,
        "view_weights": w_v,
        "feature_scores": feature_scores,
        "ranked_indices": ranked_indices,
        "obj_history": obj_history,
        "time": total_time,
        "iterations": completed_iters,
    }

