import numpy as np
from sklearn.metrics.pairwise import euclidean_distances


def _vda_select_indices(X_concat, m, eps=1e-12):
    """Select m representative anchor indices using Variance-based Directly Alternate (VDA) sampling."""
    n = X_concat.shape[0]
    score = np.zeros((n, m), dtype=np.float64)

    x_std = np.std(X_concat, axis=1)
    s = x_std ** 2
    s = s / (np.max(s) + eps)
    score[:, 0] = s

    ind = np.zeros(m, dtype=int)
    ind[0] = int(np.argmax(score[:, 0]))

    for i in range(1, m):
        a1 = score[ind[i - 1], i - 1]
        a2 = score[:, i - 1]
        co = 1.0 / (1.0 + np.abs(a1 - a2) ** 0.5)
        pho = co / (np.max(co) + eps)

        score[:, i] = score[:, i - 1] * (1.0 - pho)
        score[:, i] /= (np.max(score[:, i]) + eps)

        ind[i] = int(np.argmax(score[:, i]))

    ind_sorted = np.sort(ind)
    return ind_sorted, score


def My_Bipartite_Con(X_list, m, k=10, eps=1e-12):
    """Construct view-specific anchor matrices A_list and initial bipartite graphs B_list."""
    V = len(X_list)
    n = X_list[0].shape[0]
    X_concat = np.concatenate(X_list, axis=1)
    anchor_idx, _ = _vda_select_indices(X_concat, m, eps=eps)

    A_list = [X_list[v][anchor_idx, :].copy() for v in range(V)]
    B_list = []
    for v in range(V):
        Xv = X_list[v]  # (n, d_v)
        Av = A_list[v]  # (m, d_v)

        if m == 1:
            B_list.append(np.ones((n, 1), dtype=np.float64))
            continue

        D = euclidean_distances(Xv, Av)
        idx_sorted = np.argsort(D, axis=1)
        Bv = np.zeros((n, m), dtype=np.float64)

        kk = max(1, min(k, m - 1))
        take = kk + 1

        for i in range(n):
            ids = idx_sorted[i, :take]
            di = D[i, ids]
            denom = kk * di[-1] - np.sum(di[:kk]) + eps
            w = (di[-1] - di[:kk]) / denom
            Bv[i, ids[:kk]] = w

        B_list.append(Bv)

    return A_list, B_list
