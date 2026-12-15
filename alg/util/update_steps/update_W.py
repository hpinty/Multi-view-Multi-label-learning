import numpy as np
from scipy.linalg import solve


def update_W_list(Xh_list, F, W_list, eps=1e-8):
    """Update view-specific feature weight matrices W^(v) via IRLS."""
    V = len(Xh_list)
    new_W_list = []

    for v in range(V):
        Xv = Xh_list[v]
        Wv = W_list[v]

        row_norms = np.linalg.norm(Wv, axis=1) + eps
        Gamma = np.diag(0.5 / row_norms)

        XtX = Xv.T @ Xv
        XtF = Xv.T @ F
        A = XtX + Gamma + eps * np.eye(XtX.shape[0])
        try:
            W_new = solve(A, XtF, assume_a="pos")
            if not np.all(np.isfinite(W_new)):
                raise np.linalg.LinAlgError("Non-finite W_new.")
        except np.linalg.LinAlgError:
            W_new = np.linalg.pinv(A) @ XtF

        new_W_list.append(W_new)

    return new_W_list
