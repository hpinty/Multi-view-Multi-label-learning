import numpy as np
from scipy.fft import fft, ifft

def _svt(X, tau):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s = np.maximum(s - tau, 0.0)
    return (U * s) @ Vt


def update_G(C_list, R, rho,beta):

    C_tensor = np.stack(C_list, axis=2)
    Z = C_tensor + (1.0 / rho) * R

    Zf = fft(Z, axis=2)
    Gf = np.empty_like(Zf, dtype=complex)
    V = Z.shape[2]
    tau = beta / rho

    for k in range(V):
        Gf[:, :, k] = _svt(Zf[:, :, k], tau)

    G = np.real(ifft(Gf, axis=2))
    return G
