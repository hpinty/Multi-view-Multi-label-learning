import numpy as np

def check_convergence(C_list, E_list, B_list, G, tol=1e-6):
    V = len(C_list)
    r1, r2 = 0.0, 0.0
    for v in range(V):
        diff1 = np.max(np.abs(B_list[v] - C_list[v] - E_list[v]))   # ||B - C - E||
        diff2 = np.max(np.abs(C_list[v] - G[:, :, v]))              # ||C - G||
        r1 = max(r1, diff1)
        r2 = max(r2, diff2)

    r_max = max(r1, r2)
    converged = (r_max <= tol)

    info = {"r1": r1, "r2": r2, "r_max": r_max}
    return converged, info
