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
    from umbra_threshold import compute_umbra_threshold_ic, compute_umbra_threshold_gamma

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

            data_horizontal = np.sqrt((data_bp ** 2) + (data_bt ** 2))
            # data_gamma, data_br ile aynı şekle sahip olmalı
            data_gamma = np.zeros_like(data_br)
            data_gamma[data_br != 0] = np.arctan2(data_horizontal[data_br != 0], data_br[data_br != 0])
            data_gamma[data_br == 0] = np.pi / 2  # 90 derece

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
            """
            plot_filtered_spots_ic_vs_b(
                ic_data=data_ic,
                b_data=data_b,
                spot_mask_filtered=filtered_mask,
                umbra_mask=umbra_mask_ic,
                filename_ic=filename_ic,
                filename_b=filename_b,
                header_ic=header_ic,
                r_pixel=r_pixel)
            """


            umbra_threshold_ic, gmm_ic = compute_umbra_threshold_ic(data_ic, filtered_mask, show=True)
            umbra_threshold_gamma, gmm_gamma = compute_umbra_threshold_gamma(data_br, data_bp, data_bt, filtered_mask)

            print(f"umbra ic gmm: {umbra_threshold_ic}")
            print(f"umbra ic gmm: {umbra_threshold_gamma}")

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
            umbra_mask_ic = (data_ic < umbra_threshold_ic) & filtered_mask
            umbra_mask_gamma = (data_gamma < umbra_threshold_gamma) & filtered_mask

            plot_filtered_spots_ic_vs_b_with_gmm(
                data_ic, data_gamma,
                filtered_mask, umbra_mask_ic, umbra_mask_gamma,
                gmm_ic, umbra_threshold_gamma,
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
