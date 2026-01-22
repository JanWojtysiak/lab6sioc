import numpy as np
import matplotlib.pyplot as plt
from skimage import data, color
from skimage.util import img_as_float
import os
# Utworzenie katalogu na obrazy wyjściowe, jeśli nie istnieje
if not os.path.exists("img_out"):
    os.makedirs("img_out")


def compress_fft(signal, keep_percent):

    if signal.ndim == 1:
        fft_coeffs = np.fft.fft(signal)
    else:
        fft_coeffs = np.fft.fft2(signal)
    
    flat_coeffs = np.abs(fft_coeffs.flatten())
    flat_coeffs.sort()
    cutoff_index = int((1 - keep_percent) * len(flat_coeffs))
    threshold = flat_coeffs[cutoff_index] if cutoff_index < len(flat_coeffs) else 0


    mask = np.abs(fft_coeffs) >= threshold
    fft_compressed = fft_coeffs * mask
    
    if signal.ndim == 1:
        reconstructed = np.fft.ifft(fft_compressed).real
    else:
        reconstructed = np.fft.ifft2(fft_compressed).real

    total_coeffs = fft_coeffs.size
    kept_coeffs = np.sum(mask)
    
    info = {
        "total": total_coeffs,
        "kept": kept_coeffs,
        "ratio": kept_coeffs / total_coeffs * 100
    }
    
    return reconstructed, fft_coeffs, fft_compressed, info

t = np.linspace(0, 1, 1000, endpoint=False)
freq1, freq2 = 5, 20 # Hz
signal_1d = np.sin(2 * np.pi * freq1 * t) + 0.5 * np.sin(2 * np.pi * freq2 * t)

keep_ratio_1d = 0.02 

rec_1d, fft_1d_org, fft_1d_comp, info_1d = compress_fft(signal_1d, keep_ratio_1d)

print(f"--- DANE 1D (Suma sinusów) ---")
print(f"Oryginalna liczba współczynników: {info_1d['total']}")
print(f"Zachowana liczba współczynników: {info_1d['kept']} ({info_1d['ratio']:.2f}%)")
print(f"Teoretyczna oszczędność pamięci: {100 - info_1d['ratio']:.2f}%")

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.plot(t, signal_1d, label='Oryginał', alpha=0.7)
plt.plot(t, rec_1d, '--', label=f'Po kompresji ({info_1d["ratio"]}%)', color='red')
plt.title("Sygnał w dziedzinie czasu")
plt.legend()
plt.grid(True)

plt.subplot(2, 2, 2)
plt.plot(t, signal_1d - rec_1d, color='green')
plt.title("Błąd rekonstrukcji (Różnica)")
plt.grid(True)

plt.subplot(2, 2, 3)
plt.plot(np.fft.fftshift(np.abs(fft_1d_org)))
plt.title("Widmo amplitudowe (Oryginał)")
plt.yscale('log')
plt.grid(True)

plt.subplot(2, 2, 4)
plt.plot(np.fft.fftshift(np.abs(fft_1d_comp)), color='red')
plt.title("Widmo amplitudowe (Po kompresji)")
plt.yscale('log')
plt.grid(True)

plt.tight_layout()
plt.savefig("img_out/1d_compression.png")

image = img_as_float(data.camera())

keep_ratio_2d = 0.05

rec_img, fft_img_org, fft_img_comp, info_2d = compress_fft(image, keep_ratio_2d)


plt.figure(figsize=(12, 10))


plt.subplot(2, 2, 1)
plt.imshow(image, cmap='gray')
plt.title("Oryginał")
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(rec_img, cmap='gray')
plt.title(f"Po kompresji (zachowano {info_2d['ratio']}%)")
plt.axis('off')

plt.subplot(2, 2, 3)
spec_org = np.log1p(np.abs(np.fft.fftshift(fft_img_org)))
plt.imshow(spec_org, cmap='inferno')
plt.title("Widmo 2D (Oryginał - skala log)")
plt.axis('off')

plt.subplot(2, 2, 4)
spec_comp = np.log1p(np.abs(np.fft.fftshift(fft_img_comp)))
plt.imshow(spec_comp, cmap='inferno')
plt.title("Widmo 2D (Po kompresji - widać wyzerowania)")
plt.axis('off')

plt.tight_layout()
plt.savefig("img_out/2d_compression.png")