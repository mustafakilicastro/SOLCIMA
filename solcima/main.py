"""
from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from scipy.ndimage import label
from timer import AnalysisTimer
import os
import pandas as pd
from scipy.stats import norm

from config import HEADER_INFO, DATA_Ic_FOLDER, DATA_Br_FOLDER, DATA_Bp_FOLDER, DATA_Bt_FOLDER, HDUL, MARGIN, DATA_SAVE_AREA, MIN_MICROHEM
from open_data import load_fits_ic, load_fits_br, load_fits_bp, load_fits_bt


if __name__ == '__main__':
    from detection import get_rsun_obs_pix, solar_disk, detect_sunspots_basic, filter_small_spots
    from visualize import plot_spots_overlay_2x2, plot_filtered_spots_ic_vs_b_with_gmm, plot_gmm_ic_vs_b
    from calculation import spot_area_microhem_sphere, spot_area_error
    from roi_threshold import optimum_threshold_roi
    from umbra_threshold import compute_umbra_threshold_ic, compute_umbra_threshold_gamma_4gmm


    datasets_ic = sorted([f for f in os.listdir(DATA_Ic_FOLDER) if f.endswith(".fits")])
    datasets_br = sorted([f for f in os.listdir(DATA_Br_FOLDER) if f.endswith(".fits")])
    datasets_bp = sorted([f for f in os.listdir(DATA_Bp_FOLDER) if f.endswith(".fits")])
    datasets_bt = sorted([f for f in os.listdir(DATA_Bt_FOLDER) if f.endswith(".fits")])
    print("ANALİZ BAŞLADI.")

    results = []
    timer = AnalysisTimer()



    # Not: IC ve B dosyalarının isimleri farklı, eşleştirme manuel veya sıralı yapılacak
    for filename_ic, filename_br, filename_bp, filename_bt in zip(datasets_ic, datasets_br, datasets_bp, datasets_bt):
        print(f"\nİşleniyor: IC={filename_ic} | Br={filename_br} | Bp={filename_bp} | Bt={filename_bt}")
        timer.start()
        try:
            # IC ve B verilerini yükle
            data_ic, header_ic = load_fits_ic(filename_ic)
            data_br, header_br = load_fits_br(filename_br)
            data_bp, header_bp = load_fits_bp(filename_bp)
            data_bt, header_bt = load_fits_bt(filename_bt)

            # ----- GAMMA HESABI -----
            # yatay bileşen
            data_horizontal = np.sqrt(data_bp**2 + data_bt**2)
            # data_gamma her piksel için arctan2(y, x) ile
            data_gamma = np.degrees(np.arctan2(data_horizontal, data_br))
            # data_br = 0 olan yerlerde arctan2 zaten ±pi/2 döner, ekstra işlem gerek yok

            # Solar disk maskesi
            rsun = get_rsun_obs_pix(header_ic)
            masked_data_ic = solar_disk(data_ic, rsun, header_ic)
            median_val = header_ic.get("DATAMEDN", np.nan)
            mean_val = header_ic.get("DATAMEAN", np.nan)

            # ROI ve global sigma
            roi_list, sigma_global = optimum_threshold_roi(
                data_ic, header_ic, filename=filename_ic, roi_size=200, spacing=100, bin_method="fd", show=False
            )
            print(f"Global sigma: {sigma_global}")

            confidence = 0.9950
            alpha = 1 - confidence
            tail_prob = alpha / 2
            z = norm.ppf(1 - tail_prob)
            print(f"Z değeri: {z}")

            if mean_val < 0.999 or mean_val > 1.001:
                mean_val = 1.0000

            threshold = mean_val - (z * sigma_global)

            # Sunspot detection
            spot_mask, labeled, nspots = detect_sunspots_basic(masked_data_ic, threshold=threshold)

            # Microhem alan hesapları
            area_microhem = spot_area_microhem_sphere(spot_mask, header_ic, margin=MARGIN)
            error = spot_area_error(area_microhem, header_ic, rsun_error=0.1, cdelt_error=0.01, mask_error_frac=0.05)

            # Küçük spotları filtrele
            filtered_mask, filtered_labeled, nspots = filter_small_spots(
                spot_mask, labeled, header_ic, margin=MARGIN, min_microhem=MIN_MICROHEM
            )

            filtered_area = spot_area_microhem_sphere(filtered_mask, header_ic, margin=MARGIN)
            filtered_error = spot_area_error(filtered_area, header_ic, rsun_error=0.1, cdelt_error=0.01, mask_error_frac=0.05)


            # Header bilgileri ve r_pixel
            mean_rms = header_ic.get("DATARMS", np.nan)
            min_val = header_ic.get("DATAMIN", np.nan)
            rsun_obs = header_ic.get("RSUN_OBS", np.nan)
            cdelt1 = header_ic.get("CDELT1", 1.0)
            cdelt2 = header_ic.get("CDELT2", cdelt1)
            cdelt = (cdelt1 + cdelt2) / 2
            r_pixel = rsun_obs / cdelt

            ic_x = header_ic.get("CRPIX1", np.nan)
            ic_y = header_ic.get("CRPIX2", np.nan)
            Br_x = header_br.get("CRPIX1", np.nan)
            Br_y = header_br.get("CRPIX2", np.nan)
            Bp_x = header_bp.get("CRPIX1", np.nan)
            Bp_y = header_bp.get("CRPIX2", np.nan)
            Bt_x = header_bt.get("CRPIX1", np.nan)
            Bt_y = header_bt.get("CRPIX2", np.nan)

            print(f"Ic_x: {ic_x}, Ic_y: {ic_y}")
            print(f"Br_x: {Br_x}, Br_y: {Br_y}")
            print(f"Bp_x: {Bp_x}, Bp_y: {Bp_y}")
            print(f"Bt_x: {Bt_x}, Bt_y: {Bt_y}")

            # Görselleştirme
            # plot_spots_overlay_2x2(data_ic, labeled, spot_mask, filtered_labeled, filtered_mask)

            umbra_threshold_ic, gmm_ic = compute_umbra_threshold_ic(data_ic, filtered_mask, show=True)
            cut1, cut2, cut3, cut4, gmm_gamma = compute_umbra_threshold_gamma_4gmm(data_br, data_bp, data_bt, filtered_mask)

            print("Kesim 1:", cut1)
            print("Kesim 2:", cut2)
            print("Kesim 3:", cut3)
            print("Kesim 4:", cut4)

            print(f"umbra ic gmm: {umbra_threshold_ic}")

            plot_gmm_ic_vs_b(
                data_ic=data_ic,
                data_br=data_br,
                data_bp=data_bp,
                data_bt=data_bt,
                filtered_mask=filtered_mask,
                gmm_ic=gmm_ic,
                gmm_gamma=gmm_gamma
            )

            # Umbra maskesi:
            umbra_mask_ic = (data_ic < umbra_threshold_ic) & filtered_area
            umbra_mask_gamma = ((data_gamma < cut1) | (data_gamma > cut4)) & filtered_area


            plot_filtered_spots_ic_vs_b_with_gmm(
                data_ic, data_br, data_bp, data_bt,
                filtered_area, umbra_mask_ic, umbra_mask_gamma,
                filename_ic, filename_br,
                header_ic, r_pixel
            )


            # Sonuçları kaydet
            results.append({
                "dosya_ismi_ic": filename_ic,
                "dosya_ismi_b": filename_br,
                "median": median_val,
                "mean": mean_val,
                "mean_rms": mean_rms,
                "min": min_val,
                "rsun_obs": rsun_obs,
                "sigma_val": sigma_global,
                "z value": z,
                "threshold": threshold,
                "r_pixel": r_pixel,
                "corr_area": round(area_microhem, 2),
                "corr_error": round(error, 2),
                "filt_area": round(filtered_area, 2),
                "filt_error": round(filtered_error, 2)
            })

            elapsed = timer.stop()
            print(f"{filename_ic} İşlem Tamamlandı. Spot sayısı: {nspots}")
            print(f"Dosya analiz süresi: {elapsed:.2f} saniye")

        except Exception as e:
            elapsed = timer.stop()
            print(f"Hata oluştu: {e}")
            print(f"{filename_ic} dosya için timer durduruldu. Geçen süre: {elapsed:.2f} saniye")

    # Excel kaydet
    timer.report()
    save_file_path = DATA_SAVE_AREA
    os.makedirs(os.path.dirname(save_file_path), exist_ok=True)

    if os.path.exists(save_file_path) and os.path.getsize(save_file_path) > 0:
        existing_df = pd.read_excel(save_file_path, engine="openpyxl")
        combined_df = pd.concat([existing_df, pd.DataFrame(results)], ignore_index=True)
    else:
        combined_df = pd.DataFrame(results)

    combined_df.to_excel(save_file_path, index=False, engine="openpyxl")
    print(f"\nTüm sonuçlar {save_file_path} dosyasına kaydedildi.")
    print("TÜM FITS DOSYALARI TAMAMLANDI.")
"""

from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from scipy.ndimage import label
from timer import AnalysisTimer
import os
import pandas as pd
from scipy.stats import norm

from config import (
    HEADER_INFO, DATA_Ic_FOLDER, DATA_Br_FOLDER,
    DATA_Bp_FOLDER, DATA_Bt_FOLDER,
    HDUL, MARGIN, DATA_SAVE_AREA, MIN_MICROHEM
)

from open_data import (
    load_fits_ic, load_fits_br,
    load_fits_bp, load_fits_bt
)

if __name__ == "__main__":

    from detection import (
        get_rsun_obs_pix, solar_disk,
        detect_sunspots_basic, filter_small_spots
    )

    from visualize import (
        plot_filtered_spots_ic_vs_b_with_gmm,
        plot_gmm_ic_vs_b
    )

    from calculation import (
        spot_area_microhem_sphere,
        spot_area_error
    )

    from roi_threshold import optimum_threshold_roi
    from umbra_threshold import (
        compute_umbra_threshold_ic,
        compute_umbra_threshold_gamma_4gmm
    )

    datasets_ic = sorted(f for f in os.listdir(DATA_Ic_FOLDER) if f.endswith(".fits"))
    datasets_br = sorted(f for f in os.listdir(DATA_Br_FOLDER) if f.endswith(".fits"))
    datasets_bp = sorted(f for f in os.listdir(DATA_Bp_FOLDER) if f.endswith(".fits"))
    datasets_bt = sorted(f for f in os.listdir(DATA_Bt_FOLDER) if f.endswith(".fits"))

    print("ANALİZ BAŞLADI.")
    timer = AnalysisTimer()
    results = []

    for fname_ic, fname_br, fname_bp, fname_bt in zip(
        datasets_ic, datasets_br, datasets_bp, datasets_bt
    ):

        print(f"\nİşleniyor: {fname_ic}")
        timer.start()

        try:
            # --------------------------------------------------
            # VERİ YÜKLEME
            # --------------------------------------------------
            data_ic, header_ic = load_fits_ic(fname_ic)
            data_br, header_br = load_fits_br(fname_br)
            data_bp, header_bp = load_fits_bp(fname_bp)
            data_bt, header_bt = load_fits_bt(fname_bt)

            # --------------------------------------------------
            # GAMMA
            # --------------------------------------------------
            data_horizontal = np.sqrt(data_bp**2 + data_bt**2)
            data_gamma = np.degrees(np.arctan2(data_horizontal, data_br))

            # --------------------------------------------------
            # SOLAR DİSK
            # --------------------------------------------------
            rsun = get_rsun_obs_pix(header_ic)
            masked_ic = solar_disk(data_ic, rsun, header_ic)

            mean_val = header_ic.get("DATAMEAN", 1.0)
            if not (0.999 < mean_val < 1.001):
                mean_val = 1.0

            # --------------------------------------------------
            # ROI + EŞİK
            # --------------------------------------------------
            _, sigma_global = optimum_threshold_roi(
                data_ic, header_ic,
                filename=fname_ic,
                roi_size=200,
                spacing=100,
                bin_method="fd",
                show=False
            )

            z = norm.ppf(0.9975)
            threshold = mean_val - z * sigma_global

            # --------------------------------------------------
            # SPOT TESPİTİ
            # --------------------------------------------------
            spot_mask, labeled, _ = detect_sunspots_basic(
                masked_ic, threshold
            )

            # --------------------------------------------------
            # TOPLAM ALAN (RAPOR AMAÇLI)
            # --------------------------------------------------
            total_area = spot_area_microhem_sphere(
                spot_mask, header_ic, margin=MARGIN
            )

            # --------------------------------------------------
            # KÜÇÜK SPOT FİLTRESİ (GENEL)
            # --------------------------------------------------
            filtered_mask, filtered_labeled, _ = filter_small_spots(
                spot_mask, labeled, header_ic,
                margin=MARGIN,
                min_microhem=MIN_MICROHEM
            )

            # --------------------------------------------------
            # ======= µHem UYUMLU HIZLI ALAN HESABI =======
            # --------------------------------------------------
            ny, nx = filtered_labeled.shape
            ys, xs = np.indices((ny, nx))

            cx = header_ic["CRPIX1"] - 1
            cy = header_ic["CRPIX2"] - 1

            cdelt = np.mean([header_ic["CDELT1"], header_ic["CDELT2"]])
            rsun_pix = header_ic["RSUN_OBS"] / cdelt

            r_pix = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
            inside_disk = r_pix <= (rsun_pix - MARGIN)

            theta = np.zeros_like(r_pix, dtype=float)
            theta[inside_disk] = np.arcsin(r_pix[inside_disk] / rsun_pix)

            pixel_area_factor = np.zeros_like(r_pix, dtype=float)
            pixel_area_factor[inside_disk] = 1.0 / np.cos(theta[inside_disk])

            # µHem dönüşümü (AYNI NORMALİZASYON)
            disk_area = 2.0 * np.pi * rsun_pix ** 2
            microhem_map = pixel_area_factor / disk_area * 1e6

            # Label bazlı alan
            labels_flat = filtered_labeled.ravel()
            area_flat = microhem_map.ravel()

            spot_area_arr = np.bincount(
                labels_flat,
                weights=area_flat,
                minlength=filtered_labeled.max() + 1
            )
            spot_area_arr[0] = 0.0


            SMALL_SPOT_LIMIT = 100.0

            small_labels = np.where(
                (spot_area_arr > 0) &
                (spot_area_arr < SMALL_SPOT_LIMIT)
            )[0]

            small_spot_mask = np.isin(filtered_labeled, small_labels)

            big_labels = np.where(
                (spot_area_arr >= SMALL_SPOT_LIMIT)
            )[0]

            big_spot_mask = np.isin(filtered_labeled, big_labels)

            # --------------------------------------------------
            # UMBRA EŞİKLERİ
            # --------------------------------------------------
            umbra_ic_thr, gmm_ic = compute_umbra_threshold_ic(
                data_ic, filtered_mask, show=False
            )

            cut1, cut2, cut3, cut4, gmm_gamma = compute_umbra_threshold_gamma_4gmm(
                data_br, data_bp, data_bt, filtered_mask
            )

            # --------------------------------------------------
            # UMBRA MASKELERİ (SADECE KÜÇÜK SPOTLAR)
            # --------------------------------------------------


            # TÜM umbralar (1,1 grafiği)
            umbra_mask_all = (
                    (data_ic < umbra_ic_thr)
                    & filtered_mask
                    & big_spot_mask
            )


            umbra_mask_gamma_small = (
                    ((data_gamma < cut1) | (data_gamma > cut4))
                    & filtered_mask
                    & small_spot_mask
            )

            plot_filtered_spots_ic_vs_b_with_gmm(
                data_ic, data_br, data_bp, data_bt,
                filtered_mask,
                umbra_mask_all,
                umbra_mask_gamma_small,
                fname_ic, fname_br,
                header_ic,
                rsun_pix
            )


            # --------------------------------------------------
            # GÖRSELLEŞTİRME
            # --------------------------------------------------
            plot_gmm_ic_vs_b(
                data_ic, data_br, data_bp, data_bt,
                filtered_mask, gmm_ic, gmm_gamma
            )
            """
            plot_filtered_spots_ic_vs_b_with_gmm(
                data_ic, data_br, data_bp, data_bt,
                filtered_mask,
                umbra_mask_ic_all,
                umbra_mask_gamma,
                fname_ic, fname_br,
                header_ic,
                r_pixel
            )
            """




            # --------------------------------------------------
            # KAYIT
            # --------------------------------------------------
            results.append({
                "file_ic": fname_ic,
                "sigma": sigma_global,
                "threshold": threshold,
                "total_area": round(total_area, 2),
                "n_spots": len(small_labels)
            })

            elapsed = timer.stop()
            print(f"Tamamlandı ({elapsed:.2f} sn)")

        except Exception as e:
            elapsed = timer.stop()
            print("HATA:", e)
            print(f"Süre: {elapsed:.2f} sn")

    # --------------------------------------------------
    # EXCEL
    # --------------------------------------------------
    timer.report()
    df = pd.DataFrame(results)
    df.to_excel(DATA_SAVE_AREA, index=False, engine="openpyxl")

    print("\nTÜM DOSYALAR BAŞARIYLA TAMAMLANDI.")
