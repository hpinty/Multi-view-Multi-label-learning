import numpy as np
from scipy.fft import fft


def l21_norm(X: np.ndarray) -> float:
    return np.linalg.norm(X, axis=1).sum()


def tubal_nuclear_norm(C_list) -> float:

    C_tensor = np.stack(C_list, axis=2)
    C_f = fft(C_tensor, axis=2)

    tnn = 0.0
    V = C_f.shape[2]
    for k in range(V):
        _, s, _ = np.linalg.svd(C_f[:, :, k], full_matrices=False)
        tnn += s.sum()

    tnn = np.real(tnn) / V
    return float(tnn)


def compute_augmented_objective(
    C_list, E_list, W_list,
    M, F, alpha,
    Xh_list, U, Y,
    L_H,
    beta, gamma, lam, mu,
    G, R, B_list, T, rho,
    verbose=True
):


    V = len(C_list)


    term_mc = 0.0
    term_fw = 0.0
    term_w  = 0.0
    for v in range(V):
        diff_MC = M - C_list[v]
        term_mc += alpha[v] * (np.linalg.norm(diff_MC, ord='fro') ** 2)

        diff_FW = Xh_list[v] @ W_list[v] - F
        term_fw += alpha[v] * (np.linalg.norm(diff_FW, ord='fro') ** 2)

        term_w  += alpha[v] * l21_norm(W_list[v])

    tnn = tubal_nuclear_norm(C_list)
    term_tnn = beta * tnn

    e_sum = 0.0
    for v in range(V):
        e_sum += l21_norm(E_list[v])
    term_e = gamma * e_sum

    term_lap = lam * float(np.trace(F.T @ L_H @ F))

    FY = F - Y
    term_semi = mu * float(np.trace(FY.T @ U @ FY))


    lag1 = 0.0
    pen1 = 0.0
    for v in range(V):
        Cv = C_list[v]
        Gv = G[:, :, v]
        Rv = R[:, :, v]
        diff1 = Cv - Gv

        lag1 += np.sum(Rv * diff1)
        pen1 += 0.5 * rho * (np.linalg.norm(diff1, ord='fro') ** 2)

    lag2 = 0.0
    pen2 = 0.0
    for v in range(V):
        Cv = C_list[v]
        Ev = E_list[v]
        Bv = B_list[v]
        Tv = T[:, :, v]
        diff2 = Bv - Cv - Ev

        lag2 += np.sum(Tv * diff2)
        pen2 += 0.5 * rho * (np.linalg.norm(diff2, ord='fro') ** 2)

    base = term_mc + term_fw + term_w + term_tnn + term_e + term_lap + term_semi
    L_aug = base + lag1 + pen1 + lag2 + pen2



    return float(L_aug)
