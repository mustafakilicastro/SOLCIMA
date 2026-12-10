import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# ==========================================
# PARAMETRELER
# ==========================================

MARGIN = 5        # pixel
NBINS_MU = 40     # mu bin sayısı
NBINS_HIST = 100  # histogram bin sayısı


# ==========================================
# LIMB DARKENING MODEL
# ==========================================

def limb_polynomial(mu, a0, a1, a2, a3, a4):
    return a0 + a1*mu + a2*mu**2 + a3*mu**3 + a4*mu**4


# ==========================================
# MAIN FUNCTION
# ==========================================

def remove_limb_darkening(fits_file):

    # ------------------------------
    # FITS oku
    # ------------------------------
    hdul = fits.open(fits_file)
    data = hdul[1].data.astype(float)
    header = hdul[1].header

    ny, nx = data.shape

    # ------------------------------
    # Solar disk parametreleri
    # ------------------------------
    cx = header['CRPIX1']
    cy = header['CRPIX2']
    rsun = header['RSUN_OBS'] / header['CDELT1']

    # ------------------------------
    # Koordinat grid
    # ------------------------------
    y, x = np.indices((ny, nx))
    r = np.sqrt((x-cx)**2 + (y-cy)**2)

    # ------------------------------
    # mu hesapla
    # ------------------------------
    mu = np.full_like(data, np.nan)

    inside_disk = r <= rsun
    inside_safe = r <= rsun - MARGIN

    mu[inside_safe] = np.sqrt(1 - (r[inside_safe]/rsun)**2)

    # ------------------------------
    # QUIET SUN: μ-binning + MODE
    # ------------------------------
    mu_bins = np.linspace(0.1, 1.0, NBINS_MU)

    mu_centers = []
    I_centers = []

    for i in range(len(mu_bins)-1):

        mask = (
            (mu >= mu_bins[i]) &
            (mu < mu_bins[i+1]) &
            inside_safe
        )

        values = data[mask]

        if len(values) < 50:
            continue

        hist, bin_edges = np.histogram(values, bins=NBINS_HIST)

        idx = np.argmax(hist)
        I_mode = 0.5 * (bin_edges[idx] + bin_edges[idx+1])

        mu_center = 0.5 * (mu_bins[i] + mu_bins[i+1])

        mu_centers.append(mu_center)
        I_centers.append(I_mode)

    mu_fit = np.array(mu_centers)
    I_fit = np.array(I_centers)

    # ------------------------------
    # Normalize (çok önemli)
    # ------------------------------
    I_fit = I_fit / np.max(I_fit)

    # ------------------------------
    # Polynomial fit
    # ------------------------------
    popt, pcov = curve_fit(limb_polynomial, mu_fit, I_fit)

    print("\nLimb darkening coefficients:")
    for i, val in enumerate(popt):
        print(f"a{i} =", val)

    # ------------------------------
    # Limb model image
    # ------------------------------
    limb_model = limb_polynomial(mu, *popt)

    # ------------------------------
    # Normalize image
    # ------------------------------
    flattened = data / limb_model

    median_val = np.nanmedian(flattened[inside_safe])
    flattened = flattened / median_val

    # disk dışı mask
    flattened[~inside_safe] = np.nan

    return data, flattened, limb_model, mu, mu_fit, I_fit, popt


# ==========================================
# RUN
# ==========================================

fits_file = "DATA_Ic_FOLDER/Ic_DATA/mdi.fd_Ic.20010517_111200_TAI.data.fits"

original, nolimb, model, mu, mu_fit, I_fit, popt = remove_limb_darkening(fits_file)


# ==========================================
# PLOTS
# ==========================================

plt.figure(figsize=(20,5))

# ------------------------------
# Original
# ------------------------------
plt.subplot(141)
plt.imshow(original, cmap='gray', vmin=0)
plt.title("Original MDI Ic")
plt.colorbar()

# ------------------------------
# Model
# ------------------------------
plt.subplot(142)
plt.imshow(model, cmap='gray')
plt.title("Limb Model")
plt.colorbar()

# ------------------------------
# Corrected
# ------------------------------
plt.subplot(143)
plt.imshow(nolimb, cmap='gray')
plt.title("Limb Darkening Removed")
plt.colorbar()


# ------------------------------
# Fit kontrol grafiği
# ------------------------------
plt.subplot(144)

plt.scatter(mu_fit, I_fit, s=10, label="Quiet Sun (mode)")

mu_line = np.linspace(0.1, 1.0, 200)
plt.plot(mu_line, limb_polynomial(mu_line, *popt),
         'r-', label="Fit")

plt.xlabel("mu")
plt.ylabel("Normalized Intensity")
plt.title("Limb Darkening Fit")
plt.legend()

plt.tight_layout()
plt.show()