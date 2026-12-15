import numpy as np


def update_E(B_list, C_list, T, rho, gamma, eps=2.2204e-16):
    """Update view-specific L2,1-regularized sparse error matrices E^(v)."""
    V = len(C_list)
    new_E_list = []
    for v in range(V):
        D = B_list[v] - C_list[v] + (1.0 / rho) * T[:, :, v]
        norms = np.linalg.norm(D, axis=1, keepdims=True) + eps
        scale = np.maximum(0.0, 1.0 - (gamma / (rho * norms)))
        new_E_list.append(scale * D)
    return new_E_list
