def update_C(C_list, B_list, E_list, M, alpha, R, G, T, rho):
    """Update view-specific consensus bipartite graphs C^(v)."""
    V = len(C_list)
    new_C_list = []
    for v in range(V):
        A_v = B_list[v] - E_list[v] + (1.0 / rho) * T[:, :, v]
        B_aux_v = G[:, :, v] - (1.0 / rho) * R[:, :, v]
        num = 2.0 * alpha[v] * M + rho * (A_v + B_aux_v)
        den = 2.0 * (alpha[v] + rho)
        new_C_list.append(num / den)
    return new_C_list
