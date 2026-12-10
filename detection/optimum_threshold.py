import numpy as np
import os
import pandas as pd
from scipy.ndimage import label
from calculation import spot_area_microhem_sphere
from open_data import load_fits, DATA_Ic_FOLDER, SUNSPOTLESS

def find_optimum_threshold(data, header, margin=5, min_microhem=1, verbose=True):
    if "DATAMEDN" not in header:
        raise KeyError("FITS header içinde 'DATAMEDN' bulunamadı.")

    median_val = header["DATAMEDN"]
    thresholds_coarse = np.arange(0.5, 1.01, 0.01)
    factor = 1.01  # fallback

    # ---------- Coarse tarama ----------
    for t in thresholds_coarse:
        mask = data < (t * median_val)
        labeled, nlabels = label(mask)

        print(f"[COARSE] t={t:.2f} → nlabels={nlabels}")

        if nlabels == 0:
            continue

        if any(
            np.sum(labeled == label_id) > 2 and
            spot_area_microhem_sphere(labeled == label_id, header, margin) >= min_microhem
            for label_id in range(1, nlabels + 1)
        ):
            factor = t
            print(f" --> DURDU (>= {min_microhem} bulundu)")
            break

    # ---------- Fine tarama ----------
    fine_thresholds = np.arange(factor - 0.005, factor, 0.005)
    for t in fine_thresholds:
        mask = data < (t * median_val)
        labeled, nlabels = label(mask)

        print(f"[FINE] t={t:.3f} → nlabels={nlabels}")

        if nlabels == 0:
            continue

        if any(
            np.sum(labeled == label_id) > 2 and
            spot_area_microhem_sphere(labeled == label_id, header, margin) >= min_microhem
            for label_id in range(1, nlabels + 1)
        ):
            print(f" --> DURDU (>= {min_microhem} bulundu)")
            factor = t + 0.005
            break

    intensity_threshold = (factor - 0.005) * median_val
    return factor, intensity_threshold

# ---------- Ana döngü ----------
if __name__ == "__main__":
    datasets = sorted([f for f in os.listdir(SUNSPOTLESS) if f.endswith(".fits")])
    print("ANALİZ BAŞLADI.")

    results = []

    for filename in datasets:
        data_path = os.path.join(SUNSPOTLESS, filename)
        print(f"\nİşleniyor: {filename}")

        data, header = load_fits(data_path, header_info=False)

        t_factor, threshold = find_optimum_threshold(data, header, margin=10, min_microhem=1.0, verbose=True)

        # Header bilgilerini al
        median_val = header.get("DATAMEDN", np.nan)
        mean_val = header.get("DATAMEAN", np.nan)
        mean_rms = header.get("DATARMS", np.nan)
        min_val = header.get("DATAMIN", np.nan)
        max_val = header.get("DATAMAX", np.nan)
        rsun_obs = header.get("RSUN_OBS", np.nan)

        # r_pixel hesapla
        cdelt1 = header.get("CDELT1", 1.0)
        cdelt2 = header.get("CDELT2", cdelt1)
        cdelt = (cdelt1 + cdelt2) / 2
        r_pixel = rsun_obs / cdelt

        # Satırı results listesine ekle
        results.append({
            "dosya_ismi": filename,
            "median": median_val,
            "mean": mean_val,
            "mean_rms": mean_rms,
            "min": min_val,
            "max": max_val,
            "rsun_obs": rsun_obs,
            "t_factor": t_factor,
            "threshold": threshold,
            "r_pixel": r_pixel
        })

    # Excel dosyasına kaydet
    df = pd.DataFrame(results)
    df.to_excel("optimum_thresholds_2017.xlsx", index=False)
    print("\nTüm sonuçlar 'optimum_thresholds_2017.xlsx' dosyasına kaydedildi.")
