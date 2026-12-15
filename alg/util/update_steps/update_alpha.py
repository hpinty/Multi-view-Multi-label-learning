import numpy as np

def update_alpha(C_list, M, eps=2.2204e-16):
    V = len(C_list)
    dist = np.zeros(V)
    for v in range(V):
        dist[v] = np.linalg.norm(M - C_list[v], 'fro')
    inv_dist = 1.0 / (2.0 * dist + eps)
    alpha = inv_dist / np.sum(inv_dist)
    return alpha
