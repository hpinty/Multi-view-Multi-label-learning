import numpy as np


def Split_Views(X, x_view, l):
    """Split concatenated multi-view matrix X (n, sum(d_v)) into per-view matrices and weight matrices."""
    view_dims = [int(d) for d in np.asarray(x_view).ravel()]
    V = len(view_dims)
    n = X.shape[0]
    if sum(view_dims) != X.shape[1]:
        raise ValueError(
            f"Sum of `x_view` ({sum(view_dims)}) does not match `X.shape[1]` ({X.shape[1]})."
        )

    X_list = []
    W_list = []
    offset = 0
    for dim in view_dims:
        X_list.append(X[:, offset:offset + dim])
        W_list.append(np.random.rand(dim, l))
        offset += dim

    return X_list, W_list, V, n
