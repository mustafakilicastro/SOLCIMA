import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ==========================================
# PARAMETRELER
# ==========================================
MARGIN = 5

# REFERANS FITS (veritabanından gelen nolimbdark veri)
reference_fits = "mdi.fd_Ic_interp.20000101_124800_TAI.data.fits"


# ==========================================
# LIMB DARKENING MODEL
# ==========================================
def limb_polynomial(mu, a0, a1, a2, a3, a4):
    return a0 + a1*mu + a2*mu**2 + a3*mu**3 + a4*mu**4


# ==========================================
# LIMB DARK REMOVAL
# ==========================================
def remove_limb_darkening(fits_file):

    hdul = fits.open(fits_file)
    data = hdul[1].data.astype(float)
    header = hdul[1].header

    ny, nx = data.shape

    cx = header['CRPIX1']
    cy = header['CRPIX2']
    rsun = header['RSUN_OBS'] / header['CDELT1']

    y, x = np.indices((ny, nx))
    r = np.sqrt((x-cx)**2 + (y-cy)**2)

    mu = np.full_like(data, np.nan)
    inside_mu = r <= rsun - MARGIN
    mu[inside_mu] = np.sqrt(1 - (r[inside_mu]/rsun)**2)

    inside = r <= rsun

    # Quiet Sun seçimi
    disk_pixels = data[inside]
    p_low = np.nanpercentile(disk_pixels, 2)
    p_high = np.nanpercentile(disk_pixels, 98)

    quiet_mask = (
        (data > p_low) &
        (data < p_high) &
        (r < rsun - MARGIN) &
        inside
    )

    mu_fit = mu[quiet_mask]
    I_fit = data[quiet_mask]

    good = np.isfinite(mu_fit) & np.isfinite(I_fit)
    mu_fit = mu_fit[good]
    I_fit = I_fit[good]

    # Fit
    popt, _ = curve_fit(limb_polynomial, mu_fit, I_fit)
    a0, a1, a2, a3, a4 = popt

    print("\nLimb darkening coefficients:")
    print(f"a0={a0}, a1={a1}, a2={a2}, a3={a3}, a4={a4}")

    limb_model = limb_polynomial(mu, a0, a1, a2, a3, a4)

    flattened = data / limb_model
    flattened[r > rsun - MARGIN] = np.nan

    return data, flattened, limb_model, mu, r, rsun


# ==========================================
# VERİLERİ HAZIRLA
# ==========================================
fits_file = "mdi.fd_Ic.20000101_124800_TAI.data.fits"

original, nolimb, model, mu, r, rsun = remove_limb_darkening(fits_file)

# REFERANS VERİYİ OKU
with fits.open(reference_fits) as hdul:
    ref_data = hdul[1].data.astype(float)

# ==========================================
# BOYUT KONTROLÜ
# ==========================================
if nolimb.shape != ref_data.shape:
    raise ValueError(f"Boyutlar farklı: {nolimb.shape} vs {ref_data.shape}")

# ==========================================
# MASK (çok önemli)
# ==========================================
mask = np.isfinite(nolimb) & np.isfinite(ref_data) & (r <= rsun - MARGIN)

# ==========================================
# FARK HESABI
# ==========================================
diff = np.full_like(nolimb, np.nan)
diff[mask] = nolimb[mask] - ref_data[mask]

# Alternatif (daha bilimsel):
# diff[mask] = (nolimb[mask] - ref_data[mask]) / ref_data[mask]

# ==========================================
# METRİKLER
# ==========================================
mean_diff = np.nanmean(diff)
std_diff  = np.nanstd(diff)
rmse      = np.sqrt(np.nanmean(diff**2))

print("\n--- COMPARISON METRICS ---")
print("Mean :", mean_diff)
print("STD  :", std_diff)
print("RMSE :", rmse)

# ==========================================
# GÖRSELLEŞTİRME (3 PANEL)
# ==========================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# --- SENİN VERİN ---
im0 = axes[0].imshow(nolimb, origin='lower', cmap='gray')
axes[0].set_title("My No Limb Darkening")
plt.colorbar(im0, ax=axes[0], fraction=0.046)

# --- REFERANS ---
im1 = axes[1].imshow(ref_data, origin='lower', cmap='gray')
axes[1].set_title("Reference Data")
plt.colorbar(im1, ax=axes[1], fraction=0.046)

# --- FARK ---
vmax = np.nanmax(np.abs(diff))
im2 = axes[2].imshow(diff, origin='lower', cmap='seismic',
                     vmin=-vmax, vmax=vmax)
axes[2].set_title("Pixel Difference (My - Ref)")
plt.colorbar(im2, ax=axes[2], fraction=0.046)

for ax in axes:
    ax.set_xlabel("X pixel")
    ax.set_ylabel("Y pixel")

plt.tight_layout()
plt.show()