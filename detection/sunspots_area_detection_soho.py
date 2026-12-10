# sunspots_area_detection.py

import os
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.stats import norm
import matplotlib.pyplot as plt
import time
import pwlf
from astropy.time import Time
from astropy.coordinates import get_sun
import astropy.units as u
from scipy.optimize import curve_fit

from config import (
    DATA_Ic_FOLDER, DATA_SAVE_AREA, MARGIN, MIN_MICROHEM
)

from detection import (
    get_rsun_obs_pix, solar_disk,
    detect_sunspots_basic, filter_small_spots
)

from calculation import spot_area_microhem_sphere, spot_area_error
from roi_threshold_soho import optimum_threshold_roi, visualize_fits_with_overlays

"""
# =========================================================
# LIMB DARKENING REMOVAL
# =========================================================

def limb_polynomial(mu, a0, a1, a2, a3, a4):
    return a0 + a1*mu + a2*mu**2 + a3*mu**3 + a4*mu**4


def remove_limb_darkening(fits_file, margin=5):

    hdul = fits.open(fits_file)
    data = hdul[1].data.astype(float)
    header = hdul[1].header

    ny, nx = data.shape
    cx = header['CRPIX1']
    cy = header['CRPIX2']
    rsun = header['RSUN_OBS'] / header['CDELT1']

    y, x = np.indices((ny, nx))
    r = np.sqrt((x - cx)**2 + (y - cy)**2)

    # sadece güneş diski içi piksel maskesi (margin ile)
    inside = r <= rsun

    mu = np.full_like(data, np.nan)
    mu[inside] = np.sqrt(1 - (r[inside] / rsun)**2)

    # sadece disk içi pikseller üzerinden percentile hesapla
    disk_pixels = data[inside]
    p_low = np.nanpercentile(disk_pixels, 2)
    p_high = np.nanpercentile(disk_pixels, 98)

    quiet_mask = (data > p_low) & (data < p_high) & inside

    mu_fit = mu[quiet_mask]
    I_fit = data[quiet_mask]

    good = np.isfinite(mu_fit) & np.isfinite(I_fit)
    mu_fit = mu_fit[good]
    I_fit = I_fit[good]

    # limb darkening polinom fit
    popt, _ = curve_fit(limb_polynomial, mu_fit, I_fit)

    # limb model
    limb_model = limb_polynomial(mu, *popt)

    # normalize et ve disk dışını NaN yap
    flattened = data / limb_model
    flattened[~inside] = np.nan

    return flattened, header

"""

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

def remove_limb_darkening(fits_file, margin=MARGIN):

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

    return flattened, header



# =========================================================
# MAIN PROGRAM
# =========================================================

if __name__ == "__main__":

    t_global_start = time.perf_counter()

    datasets_ic = sorted(
        f for f in os.listdir(DATA_Ic_FOLDER) if f.endswith(".fits")
    )

    results_all = []
    total_area_rows = []
    file_times = []

    for fn_ic in datasets_ic:

        t_file_start = time.perf_counter()
        print(f"\nİşleniyor: {fn_ic}")

        try:
            fits_path = os.path.join(DATA_Ic_FOLDER, fn_ic)

            # =====================================================
            # Limb darkening düzeltmesi
            # =====================================================
            ic, h = remove_limb_darkening(fits_path, margin=MARGIN)
            date_obs = h.get("DATE-OBS")
            date_only = date_obs.split("T")[0]

            rsun_pix = get_rsun_obs_pix(h)
            ic = solar_disk(ic, rsun_pix, h)

            # ROI tabanlı sigma
            roi_all, roi_filtered, sigma = optimum_threshold_roi(
                ic, h,
                roi_size=50,
                spacing=25,
                bin_method="fd",
                show=False
            )

            ### ÇOKLU ANALİZDE YORUM SATIRI YAP!!!
            visualize_fits_with_overlays(
                ic, h,
                roi_all,  # görüntü için (kırmızı/yeşil ROI)
                roi_filtered  # histogram için (TEMİZ ROI)
            )

            confidence = 0.9973
            alpha = 1 - confidence
            tail_prob = alpha / 2
            z = norm.ppf(1 - tail_prob)

            mean_val = 1.0

            # SDO / SOHO katsayılı
            #threshold = mean_val - z * 1.9848 * sigma

            # 5 katsayılı z yerine
            threshold = mean_val - 4.5 * sigma

            spot_mask, labeled, nspots = detect_sunspots_basic(ic, threshold)

            mask, labels, nspots = filter_small_spots(
                spot_mask,
                labeled,
                h,
                margin=MARGIN,
                min_microhem=MIN_MICROHEM
            )

            print(f"threshold: {threshold}, mean_val: {mean_val}, z_value={z}")

            """
            # --------------------------
            # 2️⃣ Sahte sunspot ekle (manuel)
            # --------------------------
            x_spot = 500  # istediğin x koordinatı
            y_spot = 500  # istediğin y koordinatı
            
            # yeni spot ID
            new_spot_id = nspots + 1
            
            # mask ve labels güncelle
            mask[y_spot, x_spot] = True
            labels[y_spot, x_spot] = new_spot_id
            nspots += 1

            print(f"Sahte sunspot eklendi: x={x_spot}, y={y_spot}, spot_id={new_spot_id}")
            """
            """
            # =====================================================
            # Görselleştirme
            # =====================================================
            fig, ax = plt.subplots(1, 2, figsize=(12, 5))

            ax[0].hist(
                ic[np.isfinite(ic)].ravel(),
                bins=100,
                color="black"
            )
            ax[0].axvline(
                threshold,
                color="red",
                linestyle="--",
                label="threshold"
            )
            ax[0].set_title("Ic Intensity Histogram")
            ax[0].set_xlabel("Intensity")
            ax[0].set_ylabel("Pixel count")
            ax[0].legend()

            ax[1].imshow(ic, cmap="gray", origin="lower")
            ax[1].contour(
                mask,
                levels=[0.5],
                colors="red",
                linewidths=1.5,
                origin="lower"
            )
            ax[1].set_title("Detected Sunspot Boundaries")
            ax[1].set_axis_off()

            plt.tight_layout()
            plt.show()
            """
            # =====================================================
            # Spot koordinat ve alan hesaplamaları
            # =====================================================
            x0 = h["CRPIX1"] - 1
            y0 = h["CRPIX2"] - 1

            B0 = np.deg2rad(h["CRLT_OBS"])
            P_img = np.deg2rad(h["CROTA2"])
            L0 = h["CRLN_OBS"]
            R = h["RSUN_OBS"] / abs(h["CDELT1"])

            total_spot_area = 0
            total_spot_area_err_sq = 0

            for s in range(1, nspots + 1):

                m = labels == s
                if not np.any(m):
                    continue

                area = spot_area_microhem_sphere(m, h, MARGIN)
                area_err = spot_area_error(area, h)

                total_spot_area += area
                total_spot_area_err_sq += area_err**2

                y, x = np.where(m)
                dx = np.mean(x) - x0
                dy = y0 - np.mean(y)

                x_p = dx * np.cos(P_img) - dy * np.sin(P_img)
                y_p = dx * np.sin(P_img) + dy * np.cos(P_img)

                r = np.sqrt(x_p**2 + y_p**2) / R
                if r >= 1:
                    continue

                rho = np.arcsin(r)
                psi = np.arctan2(x_p, -y_p)

                lat = np.rad2deg(
                    np.arcsin(np.sin(B0) * np.cos(rho) + np.cos(B0) * np.sin(rho) * np.cos(psi))
                )

                lon_st = np.rad2deg(
                    np.arctan2(
                        np.sin(rho) * np.sin(psi),
                        np.cos(rho) * np.cos(B0) - np.sin(rho) * np.sin(B0) * np.cos(psi)
                    )
                )

                print(f"{fn_ic} | Spot {s}: Area={area:.2f} µHem | lat={lat:.2f}°, lon={lon_st:.2f}°")

                row = {
                    "filename_ic": fn_ic,
                    "date": date_only,
                    "spot": s,
                    "area_microhem": area,
                    "area_err": area_err,
                    "lat_deg": lat,
                    "lon_car_deg": lon_st
                }

                results_all.append(row)

            total_spot_area_err = np.sqrt(total_spot_area_err_sq)

            print(f"{fn_ic} | Toplam Sunspot Alanı = {total_spot_area:.2f} µHem")

            total_area_rows.append({
                "filename_ic": fn_ic,
                "date": date_only,
                "total_area_microhem": round(total_spot_area, 2),
                "total_area_microhem_err": round(total_spot_area_err, 2),
                "data_mean": mean_val,
                "threshold": threshold
            })

            t_file_end = time.perf_counter()
            file_times.append(t_file_end - t_file_start)

            print(f"⏱ Analiz süresi ({fn_ic}): {t_file_end - t_file_start:.2f} saniye")

        except Exception as e:
            print("Hata:", e)

    # =====================================================
    # Zaman özeti
    # =====================================================
    t_global_end = time.perf_counter()
    total_elapsed = t_global_end - t_global_start

    print("\n================= ZAMAN ÖZETİ =================")
    print(f"Toplam çalışma süresi : {total_elapsed:.2f} saniye")
    if len(file_times) > 0:
        avg_time = np.mean(file_times)
        print(f"Ortalama dosya süresi : {avg_time:.2f} saniye")
        print(f"Toplam dosya sayısı   : {len(file_times)}")
    print("==============================================")

    # --------------------------------------------------
    # TÜM SPOTLAR EXCEL
    # --------------------------------------------------

    if len(results_all) > 0:

        df_all = pd.DataFrame(results_all)

        all_excel_path = os.path.join(
            DATA_SAVE_AREA,
            "ALL_SPOTS_SUMMARY.xlsx"
        )

        all_txt_path = os.path.join(
            DATA_SAVE_AREA,
            "ALL_SPOTS_SUMMARY.txt"
        )

        df_all.to_excel(all_excel_path, index=False)

        with open(all_txt_path, "w", encoding="utf-8") as f:
            f.write("filename_ic   date  total_area_microhem\n")
            for _, r in df_all.iterrows():
                f.write(
                    f"{r['filename_ic']}  "
                    f"{r['date']}  "
                    f"{r['spot']}  "
                    f"{r['area_microhem']:.2f}  "
                    f"{r['area_err']:.2f}  "
                    f"{r['lat_deg']:.2f}  "
                    f"{r['lon_car_deg']:.2f}\n"
                )

        print("\n📊 GLOBAL EXCEL OLUŞTURULDU")
        print(f"  → {all_excel_path}")

    # --------------------------------------------------
    # TOPLAM SUNSPOT ALANI EXCEL + TXT
    # --------------------------------------------------

    if len(total_area_rows) > 0:

        df_total = pd.DataFrame(total_area_rows)

        total_excel_path = os.path.join(
            DATA_SAVE_AREA,
            "TOTAL_SUNSPOT_AREA.xlsx"
        )

        total_txt_path = os.path.join(
            DATA_SAVE_AREA,
            "TOTAL_SUNSPOT_AREA.txt"
        )

        df_total.to_excel(total_excel_path, index=False)

        with open(total_txt_path, "w", encoding="utf-8") as f:
            f.write("filename_ic   date   total_area_microhem\n")
            for _, r in df_total.iterrows():
                f.write(
                    f"{r['filename_ic']}  "
                    f"{r['date']}  "
                    f"{r['total_area_microhem']:.2f}  "
                    f"{r['total_area_microhem_err']:.2f}  "
                    f"{r['data_mean']:.6f}  "
                    f"{r['threshold']:.6f}\n"
                )

        print("\n🌞 TOPLAM SUNSPOT ALANI DOSYALARI OLUŞTURULDU")
        print(f"  → {total_excel_path}")
        print(f"  → {total_txt_path}")

    else:
        print("\n⚠ Toplam sunspot alanı için veri yok.")