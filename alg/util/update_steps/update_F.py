import inspect
import numpy as np
from scipy.linalg import solve
from scipy.sparse.linalg import LinearOperator, cg

_CG_USES_RTOL = "rtol" in inspect.signature(cg).parameters


def update_F(U, Y, L_H, alpha, Xh_list, W_list, lam, mu):
    """Direct solver for joint pseudo-label matrix F."""
    n_total = Y.shape[0]
    V = len(Xh_list)
    alpha_sum = float(np.sum(alpha))

    A = mu * U + lam * L_H + alpha_sum * np.eye(n_total)
    rhs = mu * (U @ Y)
    for v in range(V):
        rhs += alpha[v] * (Xh_list[v] @ W_list[v])

    try:
        return solve(A, rhs, assume_a="pos")
    except np.linalg.LinAlgError:
        return np.linalg.pinv(A) @ rhs


def update_F_cg(U, Y, L_H, alpha, Xh_list, W_list, lam, mu, tol=1e-6, max_iter=None):
    """Conjugate Gradient (CG) solver for joint pseudo-label matrix F."""
    n_total, c = Y.shape
    V = len(Xh_list)
    alpha_sum = float(np.sum(alpha))

    rhs = mu * (U @ Y)
    for v in range(V):
        rhs += alpha[v] * (Xh_list[v] @ W_list[v])

    def matvec(x):
        return mu * (U @ x) + lam * (L_H @ x) + alpha_sum * x

    A_op = LinearOperator(
        shape=(n_total, n_total),
        matvec=matvec,
        dtype=np.float64,
    )

    cg_kwargs = {"x0": None, "maxiter": max_iter}
    if _CG_USES_RTOL:
        cg_kwargs["rtol"] = tol
    else:
        cg_kwargs["tol"] = tol

    F = np.zeros((n_total, c), dtype=np.float64)
    for i in range(c):
        b = rhs[:, i]
        f, info = cg(A_op, b, **cg_kwargs)
        if info < 0 or not np.all(np.isfinite(f)):
            F[:, i] = 0.0
        else:
            F[:, i] = f

    return F
