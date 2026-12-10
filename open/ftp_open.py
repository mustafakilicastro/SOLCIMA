from astropy.io import fits
import urllib.request
import io
import warnings
import matplotlib.pyplot as plt
import numpy as np

# --- Uyarıları kapat ---
warnings.filterwarnings('ignore', category=fits.verify.VerifyWarning)

# --- FITS dosyasının URL'si ---
url = "http://fenyi.solarobs.epss.hun-ren.hu/ftp/pub/DPD/images/2011fd_large_fits/20110402_175453_MaunaLoa.fit"

#url = "http://fenyi.solarobs.epss.hun-ren.hu/ftp/pub/DPD/images/2011magn/hmi.M_45s.20111231_131715_TAI.2.magnetogram.fits"

# --- Dosyayı bellekten oku ---
with urllib.request.urlopen(url) as response:
    data = io.BytesIO(response.read())

# --- FITS dosyasını aç ---
hdul = fits.open(data, ignore_missing_end=True)
hdul.info()

filename = "20110415_013400_Mitaka"

# --- HEADER bilgisini yazdır ---
print("\n--- FITS HEADER ---")
print(hdul[0].header)        # tüm header
# veya sadece ilk 20 kart:
# for card in hdul[0].header.cards[:20]:
#     print(card)

# --- Görüntü verisini al ---
image_data = hdul[0].data

# --- Normalizasyon (0-1 arası) ---
image_float = image_data.astype(float)
norm_data = (image_float - np.min(image_float)) / (np.max(image_float) - np.min(image_float))

# --- Görselleştir ---
fig, axs = plt.subplots(1, 2, figsize=(12, 6))

# Orijinal veri
im0 = axs[0].imshow(image_data, cmap='gray', origin='lower')
axs[0].set_title("Orijinal")
plt.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)

# Normalizasyonlu veri
im1 = axs[1].imshow(norm_data, cmap='gray_r', origin='lower')
axs[1].set_title("Normalized (0-1)")
plt.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)

plt.suptitle(filename)
plt.tight_layout()
plt.show()
