import numpy as np


def project_rows_to_simplex(M):
    """Project each row of matrix M onto the probability simplex."""
    n, m = M.shape
    M_proj = np.zeros_like(M, dtype=np.float64)
    if m == 0:
        return M_proj

    ar = np.arange(1, m + 1, dtype=np.float64)
    for i in range(n):
        v = M[i, :]
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u)
        cond = np.nonzero(u * ar > (cssv - 1.0))[0]
        rho = cond[-1] if cond.size > 0 else m - 1
        theta = (cssv[rho] - 1.0) / (rho + 1.0)
        M_proj[i, :] = np.maximum(v - theta, 0.0)

    return M_proj
