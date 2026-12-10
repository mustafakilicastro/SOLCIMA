import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from scipy.optimize import curve_fit
import pandas as pd
from open_data import load_fits

folder_path = "Deneme"

def visualize_fits_with_overlays(filename, folder_path=folder_path, roi_size=200, spacing=100,
                                 bin_method="fd", show=True, save_path=None):
    """
    FITS dosyasını yükler, görüntüler ve 33 ROI overlay ekler.
    Her ROI için Gauss fit yapılır.
    Ardından 33 ROI’nin Gauss parametrelerinin ortalaması alınarak tek bir temsilci Gauss çizilir.

    Parametreler
    ------------
    bin_method : str
        "fd" → Freedman–Diaconis kuralı ile dinamik bin sayısı
        "fixed" → Sabit bin sayısı (örnek: 160)
    """
    # === FITS verisini yükle ===
    data_path = os.path.join(folder_path, filename)
    data, header = load_fits(data_path, header_info=False)

    # === Header bilgileri ===
    center_x = header.get("CRPIX1", np.nan)
    center_y = header.get("CRPIX2", np.nan)
    rsun_obs = header.get("RSUN_OBS", np.nan)
    cdelt1 = header.get("CDELT1", 1.0)
    cdelt2 = header.get("CDELT2", cdelt1)
    cdelt = (cdelt1 + cdelt2) / 2
    r_pixel = rsun_obs / cdelt

    # === FITS görüntüsünü çiz ===
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(
        data, origin='lower', cmap='gray',
        vmin=np.nanpercentile(data, 0),
        vmax=np.nanpercentile(data, 100)
    )

    ax.set_title(f"FITS Görseli: {filename}", fontsize=12)
    ax.set_xlabel("X (piksel)")
    ax.set_ylabel("Y (piksel)")

    # === Güneş diski ===
    circle = Circle((center_x, center_y), r_pixel, color='red', fill=False, linewidth=1.5)
    ax.add_patch(circle)

    roi_coords = []

    # === 1) Ana yapı: 2-5-6-7-6-5-2 ROI dizilimi ===
    pattern = [2, 5, 6, 7, 6, 5, 2]
    vertical_spacing = roi_size * 2 + spacing
    start_y = center_y + 3 * vertical_spacing

    for row, count in enumerate(pattern):
        y_shift = start_y - row * vertical_spacing
        x_offset = (count - 1) * (roi_size * 2 + spacing) / 2
        for j in range(count):
            x_shift = center_x - x_offset + j * (roi_size * 2 + spacing)
            roi_coords.append((x_shift, y_shift))

    # === 2) ROI_new ve çevresi ===
    roi_new_x = center_x - 250
    roi_new_y = center_y + 500
    roi_coords.append((roi_new_x, roi_new_y))

    for i in range(1, 3):
        roi_coords.append((roi_new_x - i * (roi_size * 2 + 100), roi_new_y))

    roi_coords += [(2 * center_x - x, y) for (x, y) in roi_coords[-3:]]
    roi_coords += [(x, 2 * center_y - y) for (x, y) in roi_coords[-6:]]
    for i in [-1000, 1000]:
        roi_coords.append((roi_new_x, roi_new_y + i))
    roi_coords += [(x, 2 * center_y - y) for (x, y) in roi_coords[-2:]]


    # === Yinelenenleri kaldır ===
    unique_roi_coords = []
    tolerance = 1e-6
    for (x, y) in roi_coords:
        if not any(abs(x - ux) < tolerance and abs(y - uy) < tolerance for (ux, uy) in unique_roi_coords):
            unique_roi_coords.append((x, y))
    roi_coords = unique_roi_coords

    print(f"{len(roi_coords)} benzersiz ROI eklendi.\n")

    roi_list = []
    roi_gauss_params = []

    # === Gauss fonksiyonu ===
    def gauss_func(x, A, μ, σ):
        return A * np.exp(-0.5 * ((x - μ) / σ) ** 2)

    # === ROI istatistikleri ===
    for idx, (cx, cy) in enumerate(roi_coords, 1):
        x_min, x_max = int(cx - roi_size), int(cx + roi_size)
        y_min, y_max = int(cy - roi_size), int(cy + roi_size)

        roi_data = data[y_min:y_max, x_min:x_max]
        roi_data_flat = roi_data.flatten()
        roi_data_flat = roi_data_flat[~np.isnan(roi_data_flat)]

        if roi_data_flat.size == 0:
            continue

        # --- Temel istatistikler ---
        median_val = np.nanmedian(roi_data_flat)
        mean_val = np.nanmean(roi_data_flat)
        sigma_val = np.nanstd(roi_data_flat)
        min_val = np.nanmin(roi_data_flat)
        max_val = np.nanmax(roi_data_flat)

        # --- Freedman–Diaconis veya sabit bin ---
        if bin_method == "fd":
            q25, q75 = np.percentile(roi_data_flat, [25, 75])
            iqr = q75 - q25
            n = len(roi_data_flat)
            bin_width = 2 * iqr / (n ** (1/3)) if iqr > 0 else 1e-6
            bin_count = int(np.ceil((np.nanmax(roi_data_flat) - np.nanmin(roi_data_flat)) / bin_width))
            bin_count = max(10, min(bin_count, 500))
        else:
            bin_count = 160

        # --- Histogram ve Gauss fit ---
        hist_y, hist_x = np.histogram(roi_data_flat, bins=bin_count, density=True)
        centers = (hist_x[:-1] + hist_x[1:]) / 2

        try:
            popt, _ = curve_fit(gauss_func, centers, hist_y, p0=[np.max(hist_y), mean_val, sigma_val])
            A_fit, μ_fit, σ_fit = popt
            roi_gauss_params.append((μ_fit, σ_fit))
        except RuntimeError:
            A_fit, μ_fit, σ_fit = np.nan, np.nan, np.nan

        roi_list.append({
            "ROI": f"ROI_{idx}",
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max,
            "Median": median_val,
            "Mean": mean_val,
            "Sigma": sigma_val,
            "Fit_Mean": μ_fit,
            "Fit_Sigma": σ_fit,
            "Bin_Count": bin_count
        })

        rect = Rectangle((x_min, y_min), roi_size * 2, roi_size * 2,
                         linewidth=1.5, edgecolor='black', facecolor='none')
        ax.add_patch(rect)
        ax.text(x_min + 10, y_max - 15, f"ROI_{idx}",
                color='yellow', fontsize=7, weight='bold')

    # === Renk skalası ===
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Yoğunluk (Ic değerleri)")

    if show:
        plt.show()
    else:
        plt.close(fig)

    # === 33 ROI’nin Gauss fit’lerini tek bir ortalama Gauss ile temsil et ===
    roi_gauss_params = np.array(roi_gauss_params)
    μ_global = np.nanmean(roi_gauss_params[:, 0])
    σ_global = np.nanmean(roi_gauss_params[:, 1])

    # === 33 ROI histogramlarını ve tek global Gauss’u çiz ===
    plt.figure(figsize=(10, 6))

    for roi_idx, (cx, cy) in enumerate(roi_coords, 1):
        x_min, x_max = int(cx - roi_size), int(cx + roi_size)
        y_min, y_max = int(cy - roi_size), int(cy + roi_size)
        roi_data = data[y_min:y_max, x_min:x_max].flatten()
        roi_data = roi_data[~np.isnan(roi_data)]
        if roi_data.size == 0:
            continue

        # Freedman–Diaconis veya sabit bin seçimi
        if bin_method == "fd":
            q25, q75 = np.percentile(roi_data, [25, 75])
            iqr = q75 - q25
            n = len(roi_data)
            bin_width = 2 * iqr / (n ** (1/3)) if iqr > 0 else 1e-6
            bin_count = int(np.ceil((np.nanmax(roi_data) - np.nanmin(roi_data)) / bin_width))
            bin_count = max(10, min(bin_count, 500))
        else:
            bin_count = 160

        hist_y, hist_x = np.histogram(roi_data, bins=bin_count, density=True)
        centers = (hist_x[:-1] + hist_x[1:]) / 2
        plt.plot(centers, hist_y, alpha=0.25, lw=0.5)

    # Global Gauss’un normalize genliği
    A_global = 1 / (σ_global * np.sqrt(2 * np.pi))

    # X aralığı ve çizim
    x_vals = np.linspace(np.nanmin(data), np.nanmax(data), 1000)
    plt.plot(x_vals, gauss_func(x_vals, A_global, μ_global, σ_global),
             color='red', lw=2.2,
             label=f"Global Gauss Fit\nμ={μ_global:.4f}, σ={σ_global:.4f}")

    plt.title(f"ROI'lerin Gauss Fit Ortalaması (Global Temsil): {filename}\n(bin_method={bin_method})")
    plt.xlabel("Yoğunluk Değeri (Ic)")
    plt.ylabel("Olasılık Yoğunluğu (Normalize)")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.show()

    # === Excel’e eklenecek genel satır ===
    roi_list.append({
        "ROI": "GLOBAL_GAUSS",
        "Fit_Mean": μ_global,
        "Fit_Sigma": σ_global,
        "Fit_Amplitude": A_global
    })

    return roi_list


if __name__ == "__main__":
    save_excel = False  # 👉 True yaparsan Excel'e kaydeder
    bin_method = "fd"   # 👉 "fd" veya "fixed"

    datasets = sorted([f for f in os.listdir(folder_path) if f.endswith(".fits")])
    print("ANALİZ BAŞLADI.")

    if save_excel:
        excel_path = os.path.join(folder_path, "roi_statistics_globalfit.xlsx")
        writer = pd.ExcelWriter(excel_path, engine='openpyxl')

    for filename in datasets:
        print(f"\nİşleniyor: {filename}")
        roi_info = visualize_fits_with_overlays(filename, show=True, bin_method=bin_method)

        if save_excel:
            df = pd.DataFrame(roi_info)
            sheet_name = os.path.splitext(filename)[0][:30]
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            print(f"{filename} için ROI istatistikleri Excel'e yazıldı.")
        else:
            print(f"{filename} işlendi (Excel'e yazılmadı).")

    if save_excel:
        writer.close()
        print(f"\n✅ Tüm ROI istatistikleri kaydedildi: {excel_path}")
    else:
        print("\nℹ️ Excel kaydı kapalı (save_excel=False).")
