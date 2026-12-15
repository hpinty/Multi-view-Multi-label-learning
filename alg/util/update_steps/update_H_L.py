import numpy as np

def jaccard(vec1, vec2, eps=2.2204e-16):
    inter = np.minimum(vec1, vec2).sum()
    union = np.maximum(vec1, vec2).sum() + eps
    return inter / union

def build_H_and_laplacian(M, sim_thresh=0.4, eps=2.2204e-16):

    n, m = M.shape
    M = M / (np.sum(M, axis=0, keepdims=True) + eps)

    groups, used = [], set()
    for j in range(m):
        if j in used:
            continue
        G = {j}
        for k in range(j+1, m):
            if k in used:
                continue
            if jaccard(M[:, j], M[:, k]) > sim_thresh:
                G.add(k); used.add(k)
        groups.append(G)

    E = len(groups)
    N = n + m
    H = np.zeros((N, E), dtype=float)

    for e_idx, right_nodes in enumerate(groups):
        left_idx = set()
        top_p = 0.1
        for j in right_nodes:
            col = M[:, j]
            thresh = np.quantile(col, 1 - top_p)
            left_idx |= set(np.where(col >= thresh)[0])
        for i in left_idx:
            H[i, e_idx] = 1.0
        for j in right_nodes:
            H[n + j, e_idx] = 1.0

    H1 = H[:n, :]
    H2 = H[n:, :]

    d1 = np.maximum(H1.sum(axis=1), eps)
    d2 = np.maximum(H2.sum(axis=1), eps)
    D1_inv_sqrt = np.diag(1.0 / np.sqrt(d1))
    D2_inv_sqrt = np.diag(1.0 / np.sqrt(d2))

    de = np.maximum(H.sum(axis=0), eps)
    Delta_inv = np.diag(1.0 / de)


    S = D1_inv_sqrt @ H1 @ Delta_inv @ H2.T @ D2_inv_sqrt
    L_H = np.eye(N, dtype=float)
    L_H[:n, n:] -= S
    L_H[n:, :n] -= S.T

    return H, L_H
