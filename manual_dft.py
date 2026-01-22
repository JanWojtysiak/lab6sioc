import numpy as np

def get_dft_matrix(N):
    n = np.arange(N)
    k = n.reshape((N, 1))
    M = np.exp(-2j * np.pi * k * n / N)
    return M

def manual_dft_1d(signal):
    N = len(signal)
    M = get_dft_matrix(N)
    return np.dot(M, signal)

def manual_idft_1d(coeffs):
    N = len(coeffs)
    n = np.arange(N)
    k = n.reshape((N, 1))
    M_inv = np.exp(2j * np.pi * k * n / N)
    return np.dot(M_inv, coeffs) / N

def manual_dft_2d(image):
    H, W = image.shape
    M_row = get_dft_matrix(W)
    M_col = get_dft_matrix(H)
    temp = np.dot(image, M_row.T)
    fft_coeffs = np.dot(M_col, temp)
    return fft_coeffs

def manual_idft_2d(coeffs):
    H, W = coeffs.shape    
    n_w = np.arange(W); k_w = n_w.reshape((W, 1))
    M_row_inv = np.exp(2j * np.pi * k_w * n_w / W)
    n_h = np.arange(H); k_h = n_h.reshape((H, 1))
    M_col_inv = np.exp(2j * np.pi * k_h * n_h / H)
    temp = np.dot(M_col_inv, coeffs)
    reconstructed = np.dot(temp, M_row_inv.T)    
    return reconstructed / (H * W)