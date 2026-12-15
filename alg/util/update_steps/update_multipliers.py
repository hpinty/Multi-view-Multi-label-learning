import numpy as np

def update_multipliers(R, T, C_list, G, B_list, E_list, rho):

    C_tensor = np.stack(C_list, axis=2)
    B_tensor = np.stack(B_list, axis=2)
    E_tensor = np.stack(E_list, axis=2)

    R_new = R + rho * (C_tensor - G)
    T_new = T + rho * (B_tensor - C_tensor - E_tensor)

    return R_new, T_new
