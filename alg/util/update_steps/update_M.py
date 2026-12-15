import numpy as np
from ..math_utils.projections import project_rows_to_simplex


def update_M(C_list, alpha):

    V = len(C_list)
    n, m = C_list[0].shape

    weighted_sum = np.zeros((n, m))
    for v in range(V):
        weighted_sum += alpha[v] * C_list[v]
    M_tilde = weighted_sum / (np.sum(alpha) + 2.2204e-16)

    M = project_rows_to_simplex(M_tilde)
    return M
