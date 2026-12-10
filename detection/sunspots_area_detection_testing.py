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

from config import (
    DATA_Ic_FOLDER, DATA_Br_FOLDER, DATA_Bp_FOLDER, DATA_Bt_FOLDER, DATA_SAVE_AREA, MARGIN, MIN_MICROHEM
)

from open_data import load_fits_ic, load_fits_br, load_fits_bp, load_fits_bt

from detection import (
    get_rsun_obs_pix, solar_disk,
    detect_sunspots_basic, filter_small_spots
)

from calculation import spot_area_microhem_sphere, spot_area_error
from roi_threshold import optimum_threshold_roi, visualize_fits_with_overlays


if __name__ == "__main__":

    t_global_start = time.perf_counter()

    datasets_ic = sorted(f for f in os.listdir(DATA_Ic_FOLDER) if f.endswith(".fits"))
    datasets_br = sorted(f for f in os.listdir(DATA_Br_FOLDER) if f.endswith(".fits"))
    datasets_bp = sorted(f for f in os.listdir(DATA_Bp_FOLDER) if f.endswith(".fits"))
    datasets_bt = sorted(f for f in os.listdir(DATA_Bt_FOLDER) if f.endswith(".fits"))

    # --------------------------------------------------
    # GÜVENLİK: TÜM DATASETLER EŞİT OLMALI
    # --------------------------------------------------
    if not (len(datasets_ic) == len(datasets_br) ==
            len(datasets_bp) == len(datasets_bt)):
        raise RuntimeError("FITS dosya sayıları eşleşmiyor!")

    # --------------------------------------------------
    # GLOBAL LISTELER
    # --------------------------------------------------
    results_all = []
    total_area_rows = []
    file_times = []
    info_rows = []

    for fn_ic, fn_br, fn_bt, fn_bp in zip(datasets_ic, datasets_br, datasets_bt, datasets_bp):

        t_file_start = time.perf_counter()
        print(f"\nİşleniyor: {fn_ic}")

        try:

            ic, h = load_fits_ic(fn_ic)
            br, _ = load_fits_br(fn_br)
            bp, _ = load_fits_bp(fn_bp)
            bt, _ = load_fits_bt(fn_bt)

            date_obs = h.get("DATE-OBS")
            date_only = date_obs.split("T")[0]

            rsun_pix = get_rsun_obs_pix(h)
            ic = solar_disk(ic, rsun_pix, h)

            bh = np.sqrt(bp ** 2 + bt ** 2)
            B_total = np.sqrt(br ** 2 + bp ** 2 + bt ** 2)
            gamma = np.degrees(np.arctan2(bh, br))

            br_data = np.sqrt(br ** 2)

            # Ic verisi için ROI
            roi_all, roi_filtered, sigma = optimum_threshold_roi(
                ic, h,
                roi_size=200,
                spacing=100,
                bin_method="fd",
                show=False
            )

            visualize_fits_with_overlays(
                ic, h,
                roi_all,  # görüntü için (kırmızı/yeşil ROI)
                roi_filtered,  # histogram için (TEMİZ ROI)
                title_suffix="(Filtered ROI Histogram)"
            )

            # B şiddeti için ROI
            roi_all_B, roi_filtered_B, sigma_B = optimum_threshold_roi(
                B_total, h,
                roi_size=200,
                spacing=100,
                bin_method="fd",
                show=False
            )

            visualize_fits_with_overlays(
                B_total, h,
                roi_all_B,  # görüntü için (kırmızı/yeşil ROI)
                roi_filtered_B,  # histogram için (TEMİZ ROI)
                title_suffix="(Filtered ROI Histogram)"
            )


            confidence = 0.99
            alpha = 1 - confidence
            tail_prob = alpha
            #tail_prob = alpha / 2
            z = norm.ppf(1 - tail_prob)

            mean_val = h.get("DATAMEAN", 1.0)
            if not (0.999 < mean_val < 1.001):
                mean_val = 1.0

            rms_val = h.get("DATARMS")


            threshold = mean_val - z * sigma

            spot_mask, labeled, nspots = detect_sunspots_basic(ic, threshold)

            mask, labels, nspots = filter_small_spots(
                spot_mask,
                labeled,
                h,
                margin=MARGIN,
                min_microhem=MIN_MICROHEM
            )

            print(f"mean_val: {mean_val}, rms_val= {rms_val}, threshold: {threshold}, z_value={z}, yarıçap= {rsun_pix}")


            # =====================================================
            # Görselleştirme
            # =====================================================
            fig, ax = plt.subplots(1, 4, figsize=(12, 5))


            ax[0].imshow(ic, cmap="gray", origin="lower")
            ax[0].contour(
                mask,
                levels=[0.5],
                colors="red",
                linewidths=1.5,
                origin="lower"
            )
            ax[0].set_title("Detected Sunspot Boundaries")
            ax[0].set_axis_off()

            ax[1].imshow(B_total, cmap="gray", origin="lower")
            ax[1].contour(
                mask,
                levels=[0.5],
                colors="red",
                linewidths=1.5,
                origin="lower"
            )
            ax[1].set_title("B total")
            ax[1].set_axis_off()

            ax[2].imshow(br_data, cmap="gray", origin="lower")
            ax[2].contour(
                mask,
                levels=[0.5],
                colors="red",
                linewidths=1.5,
                origin="lower"
            )
            ax[2].set_title("Br")
            ax[2].set_axis_off()

            ax[3].imshow(bh, cmap="gray", origin="lower")
            ax[3].contour(
                mask,
                levels=[0.5],
                colors="red",
                linewidths=1.5,
                origin="lower"
            )
            ax[3].set_title("Bh")
            ax[3].set_axis_off()

            plt.tight_layout()
            plt.show()

            print(
                f"threshold: {threshold}, "
                f"mean_val: {mean_val}, "
                f"z_value={z}"
            )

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
                    np.arcsin(
                        np.sin(B0) * np.cos(rho)
                        + np.cos(B0) * np.sin(rho) * np.cos(psi)
                    )
                )

                lon_st = np.rad2deg(
                    np.arctan2(
                        np.sin(rho) * np.sin(psi),
                        np.cos(rho) * np.cos(B0)
                        - np.sin(rho) * np.sin(B0) * np.cos(psi)
                    )
                )

                print(
                    f"{fn_ic} | Spot {s}: "
                    f"Area={area:.2f} µHem | "
                    f"lat={lat:.2f}°, lon={lon_st:.2f}°"
                )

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

            print(
                f"{fn_ic} | Toplam Sunspot Alanı = "
                f"{total_spot_area:.2f} µHem"
            )

            total_area_rows.append({
                "filename_ic": fn_ic,
                "date": date_only,
                "total_area_microhem": round(total_spot_area, 2),
                "total_area_microhem_err": round(total_spot_area_err, 2),
                "data_mean": mean_val,
                "threshold": threshold
            })

            t_file_end = time.perf_counter()
            file_elapsed = t_file_end - t_file_start
            file_times.append(file_elapsed)

            print(
                f"⏱ Analiz süresi ({fn_ic}): "
                f"{file_elapsed:.2f} saniye"
            )

        except Exception as e:
            print("Hata:", e)

    # --------------------------------------------------
    # ZAMAN ÖZETİ
    # --------------------------------------------------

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