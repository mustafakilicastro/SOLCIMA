# nspot_ic_B_save.py
import os
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.stats import norm

from config import (
    DATA_Ic_FOLDER, DATA_Br_FOLDER, DATA_Bp_FOLDER, DATA_Bt_FOLDER,
    DATA_SAVE_AREA, MARGIN, MIN_MICROHEM
)
from open_data import load_fits_ic, load_fits_br, load_fits_bp, load_fits_bt

from detection import (
    get_rsun_obs_pix, solar_disk,
    detect_sunspots_basic, filter_small_spots
)
from calculation import spot_area_microhem_sphere, spot_area_error
from roi_threshold import optimum_threshold_roi




if __name__ == "__main__":

    datasets_ic = sorted(f for f in os.listdir(DATA_Ic_FOLDER) if f.endswith(".fits"))
    datasets_br = sorted(f for f in os.listdir(DATA_Br_FOLDER) if f.endswith(".fits"))
    datasets_bp = sorted(f for f in os.listdir(DATA_Bp_FOLDER) if f.endswith(".fits"))
    datasets_bt = sorted(f for f in os.listdir(DATA_Bt_FOLDER) if f.endswith(".fits"))

    results = []

    for fn_ic, fn_br, fn_bt, fn_bp in zip(
        datasets_ic, datasets_br, datasets_bt, datasets_bp
    ):

        print(f"İşleniyor: {fn_ic}")

        try:
            # --------------------------------------------------
            # Veri yükleme
            # --------------------------------------------------
            ic, h = load_fits_ic(fn_ic)
            br, _ = load_fits_br(fn_br)
            bp, _ = load_fits_bp(fn_bp)
            bt, _ = load_fits_bt(fn_bt)

            # --------------------------------------------------
            # Solar disk
            # --------------------------------------------------
            rsun_pix = get_rsun_obs_pix(h)

            ic = solar_disk(ic, rsun_pix, h)
            br = solar_disk(br, rsun_pix, h)

            # --------------------------------------------------
            # Threshold
            # --------------------------------------------------
            _, sigma = optimum_threshold_roi(
                ic, h, roi_size=200, spacing=100,
                bin_method="fd", show=False
            )


            confidence = 0.995
            z = norm.ppf(1 - (1 - confidence) / 2)

            mean_val = h.get("DATAMEAN", 1.0)
            if mean_val < 0.999 or mean_val > 1.001:
                mean_val = 1.0

            threshold = mean_val - z * sigma


            # --------------------------------------------------
            # Spot detection
            # --------------------------------------------------
            spot_mask, labeled, nspots = detect_sunspots_basic(ic, threshold)
            mask, labels, nspots = filter_small_spots(
                spot_mask, labeled, h,
                margin=MARGIN, min_microhem=MIN_MICROHEM
            )

            # MANUEL KONTROl
            x0_man = 4096 - h["CRPIX1"] - 1
            y0_man = 4096 - h["CRPIX2"] - 1

            # --------------------------------------------------
            # Güneş geometrisi
            # --------------------------------------------------
            x0 = h["CRPIX1"] - 1
            y0 = h["CRPIX2"] - 1

            B0 = np.deg2rad(h["CRLT_OBS"])
            P  = np.deg2rad(h["CROTA2"])
            L0 = h["CRLN_OBS"]
            print(h["CROTA2"])
            print(h["DATE-OBS"])

            # --------------------------------------------------
            # Güneş geometrisi
            # --------------------------------------------------
            x0 = h["CRPIX1"] - 1
            y0 = h["CRPIX2"] - 1

            print(h["CRLN_OBS"])
            print(h["CRLT_OBS"])
            print(h["CRVAL1"])
            print(h["CRVAL2"])


            # --------------------------------------------------
            # Spot loop
            # --------------------------------------------------
            for s in range(1, nspots + 1):

                m = labels == s
                if not np.any(m):
                    continue

                ic_mean = np.mean(ic[m])
                b_mean  = np.mean(np.abs(br[m]))

                area = spot_area_microhem_sphere(m, h, MARGIN)
                area_err = spot_area_error(area, h)

                y, x = np.where(m)
                x_mean = np.mean(x)
                y_mean = np.mean(y)

                x_mean_man = np.mean(4095 - x)
                y_mean_man = np.mean(4095 - y)

                # CCD → disk merkezine göre
                dx = x_mean - x0
                dy = y_mean - y0


                # P-angle rotasyonu
                x_p = dx * np.cos(P) - dy * np.sin(P)  # WEST +
                y_p = dx * np.sin(P) + dy * np.cos(P)  # NORTH +


                r = np.sqrt(dx**2 + dy**2) / rsun_pix
                if r >= 1:
                    continue

                rho = np.arcsin(r)
                psi = np.arctan2(x_p, y_p)

                sin_lat = (
                    np.sin(B0) * np.cos(rho) +
                    np.cos(B0) * np.sin(rho) * np.cos(psi)
                )
                lat = np.rad2deg(np.arcsin(sin_lat))

                lon_st = np.rad2deg(np.arctan2(
                    np.sin(rho) * np.sin(psi),
                    np.cos(rho) * np.cos(B0) -
                    np.sin(rho) * np.sin(B0) * np.cos(psi)
                ))


                lon_car = (L0 + lon_st) % 360.0

                # --------------------------------------------------
                # Yazdırma
                # --------------------------------------------------
                print(
                    f"Spot {s}: "
                    f"IC={ic_mean:.4f}, |B|={b_mean:.2f}, "
                    f"Area={area:.2f}±{area_err:.2f}, "
                    f"lat={lat:.2f}°, lon_st={lon_st:.2f}°, lon_car={lon_car:.2f}°"
                )


                results.append({
                    "nspot": s,
                    "microhem_area": area,
                    "microhem_error": area_err,
                    "ic_mean": ic_mean,
                    "b_mean": b_mean,
                    "x_mean_pix": x_mean_man,
                    "y_mean_pix": y_mean_man,
                    "heliographic_lat_deg": lat,
                    "heliographic_lon_stony_deg": lon_st,
                    "carrington_lon_deg": lon_car
                })

            print(f"{fn_ic} tamamlandı → {nspots} spot")

        except Exception as e:
            print(f"Hata: {e}")

    pd.DataFrame(results).to_excel(DATA_SAVE_AREA, index=False)
    print(f"Kayıt tamamlandı: {DATA_SAVE_AREA}")
