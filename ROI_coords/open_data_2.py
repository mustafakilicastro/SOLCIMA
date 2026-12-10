from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from scipy.ndimage import label
from timer import AnalysisTimer
import os
import pandas as pd
from scipy.stats import norm

from config import HEADER_INFO, DATA_Ic_FOLDER, HDUL, MARGIN, SUNSPOTLESS, DATA_SAVE_AREA, MIN_MICROHEM


def load_fits_all():
    datasets_ic = sorted([f for f in os.listdir(DATA_Ic_FOLDER) if f.endswith(".fits")])
    datasets_B = sorted([f for f in os.listdir(DATA_Ic_FOLDER) if f.endswith(".fits")])
    print("ANALİZ BAŞLADI.")

    timer = AnalysisTimer()

    for filename in datasets_ic:
        data_Ic_path = os.path.join(DATA_Ic_FOLDER, filename)
        print(f"İşleniyor: {filename}")

        timer.start()
        try:
            load_fits_ic(data_Ic_path, header_info=HEADER_INFO)
        except Exception as e:
            print(f"Hata oluştu: {e}")
        elapsed = timer.stop()

        print(f"İşlem süresi: {elapsed:.2f} saniye")
        print(f"{filename} İşlem Tamamlandı.")

    timer.report()

"""
def load_fits(data_Ic_path, header_info=HEADER_INFO):
    hdul = fits.open(data_Ic_path)
    hdu = hdul[HDUL]  # COMPRESSED_IMAGE HDU
    header = hdu.header
    data = hdu.data.astype(float)
    hdul.close()

    if header_info:
        print("========== FITS HEADER TAM LİSTE ==========")
        for key in header.keys():
            value = header[key]
            comment = header.comments[key]
            print(f"{key:20} = {value}    # {comment}")
        print("==========================================")
    else:
        print("HEADER BİLGİSİ YAZDIRILMADI")

    return data, header
"""


def load_fits_ic(filename, header_info=HEADER_INFO):
    """
    DATA_Ic_FOLDER'dan FITS dosyası yükler ve header bilgilerini döner.
    """
    path = os.path.join(DATA_Ic_FOLDER, filename)
    with fits.open(path) as hdul:
        hdu = hdul[HDUL]
        data = hdu.data.astype(float)
        header = hdu.header

    if header_info:
        print(f"========== {filename} HEADER ==========")
        for key in header.keys():
            value = header[key]
            comment = header.comments[key]
            print(f"{key:20} = {value}    # {comment}")
        print("======================================")
    return data, header


def load_fits_ic(filename, header_info=HEADER_INFO):
    """
    DATA_Ic_FOLDER'dan FITS dosyası yükler ve header bilgilerini döner.
    """
    path = os.path.join(DATA_B_FOLDER, filename)
    with fits.open(path) as hdul:
        hdu = hdul[HDUL]
        data = hdu.data.astype(float)
        header = hdu.header

    if header_info:
        print(f"========== {filename} HEADER ==========")
        for key in header.keys():
            value = header[key]
            comment = header.comments[key]
            print(f"{key:20} = {value}    # {comment}")
        print("======================================")
    return data, header




def run():
    import os
    from open_data import load_fits, load_fits_b, DATA_Ic_FOLDER, DATA_B_FOLDER
    from detection import get_rsun_obs_pix, solar_disk, detect_sunspots_basic, filter_small_spots
    from visualize import plot_spots_overlay_2x2, plot_filtered_spots_ic_vs_b
    from calculation import spot_area_microhem_sphere, spot_area_error
    from optimum_threshold import find_optimum_threshold
    from roi_threshold import optimum_threshold_roi, visualize_fits_with_overlays

    datasets = sorted([f for f in os.listdir(DATA_Ic_FOLDER) if f.endswith(".fits")])
    print("ANALİZ BAŞLADI.")

    results = []
    timer = AnalysisTimer()  # Timer başlat

    for filename in datasets:
        ic_path = os.path.join(DATA_Ic_FOLDER, filename)
        b_path = os.path.join(DATA_B_FOLDER, filename)  # B verisinin dosya adı IC ile aynı varsayılıyor
        print(f"\nİşleniyor: {filename}")

        timer.start()
        try:
            # 1) IC verisini yükle
            ic_data, header = load_fits(ic_path)

            # 2) B verisini yükle
            b_data = load_fits_b(filename)

            # 3) Solar disk maskesi
            rsun = get_rsun_obs_pix(header)
            masked_data = solar_disk(ic_data, rsun, header)
            median_val = header.get("DATAMEDN", np.nan)
            mean_val = header.get("DATAMEAN", np.nan)

            # 4) ROI ve global sigma
            roi_list, σ_global = optimum_threshold_roi(
                ic_data, header, filename=filename, roi_size=200, spacing=100, bin_method="fd", show=False
            )

            sigma_global = σ_global
            print(sigma_global)  # daha sonra kaldır
            confidence = 0.9950
            alpha = 1 - confidence
            tail_prob = alpha / 2
            z = norm.ppf(1 - tail_prob)
            print(z)  # daha sonra kaldır

            if mean_val < 0.999 or mean_val > 1.001:
                mean_val = 1.0000

            threshold = mean_val - (z * sigma_global)

            # 5) Sunspot detection
            spot_mask, labeled, nspots = detect_sunspots_basic(masked_data, threshold=threshold)

            # 6) Microhem alan hesapları
            area_microhem = spot_area_microhem_sphere(spot_mask, header, margin=MARGIN)
            error = spot_area_error(area_microhem, header, rsun_error=0.1, cdelt_error=0.01, mask_error_frac=0.05)

            print(f"Total microhem area (filtresiz) = {area_microhem:.2f}")  # daha sonra kaldır
            print(f" Corrected Microhem Area Error = {error:.2f}")  # daha sonra kaldır

            # 7) Küçük spotları filtrele
            filtered_mask, filtered_labeled, nspots = filter_small_spots(
                spot_mask, labeled, header, margin=MARGIN, min_microhem=MIN_MICROHEM
            )
            filtered_area = spot_area_microhem_sphere(filtered_mask, header, margin=MARGIN)
            filtered_error = spot_area_error(filtered_area, header, rsun_error=0.1, cdelt_error=0.01,
                                             mask_error_frac=0.05)

            print(f"Total microhem area (filtrelenmiş) = {filtered_area:.2f}")  # daha sonra kaldır
            print(f" Corrected Microhem Area Error = {filtered_error:.2f}")  # daha sonra kaldır

            # 8) Görselleştirme
            # Normal 2x2 plot
            plot_spots_overlay_2x2(ic_data, labeled, spot_mask, filtered_labeled, filtered_mask)
            # IC vs B verisi overlay
            plot_filtered_spots_ic_vs_b(ic_data, b_data, filtered_labeled, filtered_mask, b_name="DATA_B")

            # 9) Header bilgileri ve r_pixel
            mean_rms = header.get("DATARMS", np.nan)
            min_val = header.get("DATAMIN", np.nan)
            rsun_obs = header.get("RSUN_OBS", np.nan)

            # r_pixel hesapla
            cdelt1 = header.get("CDELT1", 1.0)
            cdelt2 = header.get("CDELT2", cdelt1)
            cdelt = (cdelt1 + cdelt2) / 2
            r_pixel = rsun_obs / cdelt

            # 10) Sonuçları kaydet
            results.append({
                "dosya_ismi": filename,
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
            print(f"{filename} İşlem Tamamlandı. Spot sayısı: {nspots}")
            print(f"Dosya analiz süresi: {elapsed:.2f} saniye")

        except Exception as e:
            elapsed = timer.stop()
            print(f"Hata oluştu: {e}")
            print(f"{filename} dosya için timer durduruldu. Geçen süre: {elapsed:.2f} saniye")

    # 11) Toplam rapor ve Excel kaydet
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







def run():
    import os
    from open_data import load_fits, DATA_Ic_FOLDER, HDUL
    from detection import get_rsun_obs_pix, solar_disk, detect_sunspots_basic, filter_small_spots
    from visualize import plot_spots_overlay_2x2
    from calculation import spot_area_microhem_sphere, spot_area_error
    from optimum_threshold import find_optimum_threshold
    from roi_threshold import optimum_threshold_roi, visualize_fits_with_overlays

    datasets = sorted([f for f in os.listdir(DATA_Ic_FOLDER) if f.endswith(".fits")])
    print("ANALİZ BAŞLADI.")

    results = []

    timer = AnalysisTimer()  # Timer başlat

    for filename in datasets:
        data_path = os.path.join(DATA_Ic_FOLDER, filename)
        print(f"\nİşleniyor: {filename}")

        timer.start()  # Her dosya için timer başlat
        try:
            # 1) FITS yükle
            data, header = load_fits(data_path)

            # 2) Solar disk maskesi
            rsun = get_rsun_obs_pix(header)
            masked_data = solar_disk(data, rsun, header)
            median_val = header.get("DATAMEDN", np.nan)
            mean_val = header.get("DATAMEAN", np.nan)

            roi_list, σ_global = optimum_threshold_roi(
                data, header, filename=filename, roi_size=200, spacing=100, bin_method="fd", show=False
            )

            # 2a) Opsiyonel görselleştirme
            #visualize_fits_with_overlays(data, header, roi_list, filename=filename, roi_size=200, show=True)

            sigma_global = σ_global
            print(sigma_global)  #daha sonra kaldır

            confidence = 0.9950  # %99.95 güven düzeyi
            alpha = 1 - confidence
            tail_prob = alpha / 2 #  divide 2 for two tails
            z = norm.ppf(1 - tail_prob)  # üst sınır z değeri
            print(z) # daha sonra kaldır


            #z = 3 # standart 3 sigma rule

            if mean_val >= 0.999 and mean_val <= 1.001:
                mean_val = mean_val
            else:
                mean_val = 1.0000

            threshold = mean_val - (z * sigma_global)

            # 3) Sunspot detection
            spot_mask, labeled, nspots = detect_sunspots_basic(masked_data, threshold=threshold)

            # Microhem alan hesabı
            area_microhem = spot_area_microhem_sphere(spot_mask, header, margin=MARGIN)
            error = spot_area_error(area_microhem, header, rsun_error=0.1, cdelt_error=0.01, mask_error_frac=0.05)

            print(f"Total microhem area (filtresiz) = {area_microhem:.2f}")  # daha sonra kaldır
            print(f" Corrected Microhem Area Error = {error:.2f}") # daha sonra kaldır

            # Küçük spotları filtrele
            filtered_mask, filtered_labeled, nspots = filter_small_spots(
                spot_mask, labeled, header, margin=MARGIN, min_microhem=MIN_MICROHEM
            )
            filtered_area = spot_area_microhem_sphere(filtered_mask, header, margin=MARGIN)
            filtered_error = spot_area_error(filtered_area, header, rsun_error=0.1, cdelt_error=0.01, mask_error_frac=0.05)

            print(f"Total microhem area (filtrelenmiş) = {filtered_area:.2f}") # daha sonra kaldır
            print(f" Corrected Microhem Area Error = {filtered_error:.2f}") # daha sonra kaldır

            # --- GÖRSELLEŞTİRME 2X2 PLOT ---
            plot_spots_overlay_2x2(data, labeled, spot_mask, filtered_labeled, filtered_mask)

            #plot_spots_overlay_2x2(data, labeled_full, spot_mask_full, labeled_filtered, spot_mask_filtered)
            #visualize_fits_with_overlays(data, header, roi_list, filename=None, roi_size=200, show=True)

            # Header bilgileri
            mean_rms = header.get("DATARMS", np.nan)
            min_val = header.get("DATAMIN", np.nan)
            rsun_obs = header.get("RSUN_OBS", np.nan)

            # r_pixel hesapla
            cdelt1 = header.get("CDELT1", 1.0)
            cdelt2 = header.get("CDELT2", cdelt1)
            cdelt = (cdelt1 + cdelt2) / 2
            r_pixel = rsun_obs / cdelt

            # Sonuçları listeye ekle
            results.append({
                "dosya_ismi": filename,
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

            elapsed = timer.stop()  # Timer durdur
            print(f"{filename} İşlem Tamamlandı. Spot sayısı: {nspots}")
            print(f"Dosya analiz süresi: {elapsed:.2f} saniye")

        except Exception as e:
            elapsed = timer.stop()  # Hata olsa bile timer durdur
            print(f"Hata oluştu: {e}")
            print(f"{filename} dosya için timer durduruldu. Geçen süre: {elapsed:.2f} saniye")

    # Toplam rapor
    timer.report()

    # Excel dosyasına kaydet
    save_file_path = DATA_SAVE_AREA

    """
    if os.path.exists(file_path):
        existing_df = pd.read_excel(file_path, engine="openpyxl")
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined_df = new_df

    combined_df.to_excel(file_path, index=False, engine="openpyxl")
    """

    os.makedirs(os.path.dirname(save_file_path), exist_ok=True)

    if os.path.exists(save_file_path) and os.path.getsize(save_file_path) > 0:
        existing_df = pd.read_excel(save_file_path, engine="openpyxl")
        combined_df = pd.concat([existing_df, pd.DataFrame(results)], ignore_index=True)
    else:
        combined_df = pd.DataFrame(results)

    combined_df.to_excel(save_file_path, index=False, engine="openpyxl")

    print(f"\nTüm sonuçlar {save_file_path} dosyasına kaydedildi.")
    print("TÜM FITS DOSYALARI TAMAMLANDI.")