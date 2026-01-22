import numpy as np
import matplotlib.pyplot as plt
import pywt
from skimage import data
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import mean_squared_error as mse
from skimage.util import img_as_float
import os
from manual_dft import manual_dft_2d, manual_idft_2d

if not os.path.exists('img_out'):
    os.makedirs('img_out')

image = img_as_float(data.camera())

def compress_fft(img, keep_ratio):
    fft_coeffs = manual_dft_2d(img)
    flat_coeffs = np.abs(fft_coeffs.flatten())
    flat_coeffs.sort()
    thresh_idx = int((1 - keep_ratio) * len(flat_coeffs))
    threshold = flat_coeffs[thresh_idx] if thresh_idx < len(flat_coeffs) else 0
    
    mask = np.abs(fft_coeffs) >= threshold
    compressed_fft = fft_coeffs * mask
    reconstructed = manual_idft_2d(compressed_fft).real
    return reconstructed

def compress_dwt(img, keep_ratio, wavelet='db1', level=2):
    coeffs = pywt.wavedec2(img, wavelet, level=level)   
    coeffs_arr, coeffs_slices = pywt.coeffs_to_array(coeffs)
    
    flat_coeffs = np.abs(coeffs_arr)
    flat_coeffs_sorted = np.sort(flat_coeffs)
    
    thresh_idx = int((1 - keep_ratio) * len(flat_coeffs_sorted))
    threshold = flat_coeffs_sorted[thresh_idx] if thresh_idx < len(flat_coeffs_sorted) else 0
    
    coeffs_arr_thresh = coeffs_arr * (np.abs(coeffs_arr) >= threshold)
    
    coeffs_thresh = pywt.array_to_coeffs(coeffs_arr_thresh, coeffs_slices, output_format='wavedec2')
    reconstructed = pywt.waverec2(coeffs_thresh, wavelet)
    
    reconstructed = reconstructed[:img.shape[0], :img.shape[1]] 
    return reconstructed

ratios = [0.01, 0.02, 0.05, 0.10, 0.20, 0.50] 
results_fft_psnr = []
results_dwt_psnr = []

print("Rozpoczynam porównanie (korzystając z manual_dft.py)...")

for i, r in enumerate(ratios):
    print(f"Przetwarzanie: {r*100}% ({i+1}/{len(ratios)})")
    
    rec_fft = compress_fft(image, r)
    val_fft = psnr(image, rec_fft, data_range=1.0)
    results_fft_psnr.append(val_fft)
    
    rec_dwt = compress_dwt(image, r, wavelet='db2', level=3)
    val_dwt = psnr(image, rec_dwt, data_range=1.0)
    results_dwt_psnr.append(val_dwt)

plt.figure(figsize=(10, 6))
plt.plot(ratios, results_fft_psnr, 'o-', label='FFT (Manual DFT)', color='blue')
plt.plot(ratios, results_dwt_psnr, 's-', label='DWT (Falki - db2)', color='green')
plt.xlabel('Zachowany % współczynników')
plt.ylabel('PSNR [dB]')
plt.title('Porównanie: Manualne FFT vs DWT')
plt.grid(True)
plt.legend()
plt.xscale('log')
plt.xticks(ratios, [f"{r*100}%" for r in ratios])
plt.savefig('img_out/psnr_comparison_modular.png')

# Detale dla 5%
selected_ratio = 0.05
img_fft = compress_fft(image, selected_ratio)
img_dwt = compress_dwt(image, selected_ratio, wavelet='db2', level=3)

mse_fft = mse(image, img_fft)
mse_dwt = mse(image, img_dwt)
psnr_fft = psnr(image, img_fft, data_range=1.0)
psnr_dwt = psnr(image, img_dwt, data_range=1.0)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(image, cmap='gray')
axes[0].set_title("Oryginał")
axes[0].axis('off')

axes[1].imshow(img_fft, cmap='gray')
axes[1].set_title(f"Manual FFT (5%)\nPSNR: {psnr_fft:.2f} dB\nMSE: {mse_fft:.4f}")
axes[1].axis('off')

axes[2].imshow(img_dwt, cmap='gray')
axes[2].set_title(f"DWT (5%)\nPSNR: {psnr_dwt:.2f} dB\nMSE: {mse_dwt:.4f}")
axes[2].axis('off')

plt.tight_layout()
plt.savefig('img_out/comparison_fft_dwt_modular.png')
print("Zakończono skrypt 2.")