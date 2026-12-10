import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from scipy.optimize import curve_fit
import pandas as pd
from open_data import load_fits

folder_path = "Deneme"

def visualize_fits_with_overlays(filename, folder_path=folder_path, roi_size=200, spacing=100, show=True, save_path=None):
    """
    FITS dosyasını yükler, görüntüler ve 33 ROI (bölge) overlay ekler.
    Her ROI’nin koordinatlarını ve istatistiklerini döndürür.
    Ayrıca her ROI için ve genel tek normalize Gauss fit için histogram çizer.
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
    roi_distributions = []

    # === ROI istatistikleri ===
    for idx, (cx, cy) in enumerate(roi_coords, 1):
        x_min, x_max = int(cx - roi_size), int(cx + roi_size)
        y_min, y_max = int(cy - roi_size), int(cy + roi_size)

        roi_data = data[y_min:y_max, x_min:x_max]
        roi_data_flat = roi_data.flatten()
        roi_data_flat = roi_data_flat[~np.isnan(roi_data_flat)]

        if roi_data_flat.size == 0:
            continue

        median_val = np.nanmedian(roi_data_flat)
        mean_val = np.nanmean(roi_data_flat)
        sigma_val = np.nanstd(roi_data_flat)
        min_val = np.nanmin(roi_data_flat)
        max_val = np.nanmax(roi_data_flat)

        roi_list.append({
            "ROI": f"ROI_{idx}",
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max,
            "Median": median_val,
            "Mean": mean_val,
            "Sigma": sigma_val,
            "Min": min_val,
            "Max": max_val
        })

        roi_distributions.append((f"ROI_{idx}", roi_data_flat))

        rect = Rectangle((x_min, y_min), roi_size * 2, roi_size * 2,
                         linewidth=1.5, edgecolor='black', facecolor='none')
        ax.add_patch(rect)
        ax.text(x_min + 10, y_max - 15, f"ROI_{idx}",
                color='yellow', fontsize=7, weight='bold')

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Yoğunluk (Ic değerleri)")

    if show:
        plt.show()
    else:
        plt.close(fig)

    # === 3) Normalize edilmiş olasılık yoğunluk histogramı ===
    plt.figure(figsize=(10, 6))
    all_data_combined = []

    for roi_name, data_flat in roi_distributions:
        all_data_combined.extend(data_flat)
        hist_y, hist_x = np.histogram(data_flat, bins=160, density=True)
        plt.plot((hist_x[:-1] + hist_x[1:]) / 2, hist_y, alpha=0.2, lw=0.5, label=roi_name)

    all_data_combined = np.array(all_data_combined)
    all_data_combined = all_data_combined[~np.isnan(all_data_combined)]

    # === Toplam histogram ===
    hist_y, hist_x = np.histogram(all_data_combined, bins=160, density=True)
    centers = (hist_x[:-1] + hist_x[1:]) / 2

    # --- Ortalama ve sigma ---
    μ_hist = np.average(centers, weights=hist_y)
    σ_hist = np.sqrt(np.average((centers - μ_hist) ** 2, weights=hist_y))

    # --- Gauss fonksiyonu ---
    def gauss_func(x, A, μ, σ):
        return A * np.exp(-0.5 * ((x - μ) / σ) ** 2)

    # --- Fit işlemi ---
    popt, _ = curve_fit(gauss_func, centers, hist_y, p0=[np.max(hist_y), μ_hist, σ_hist])
    A_fit, μ_fit, σ_fit = popt

    # --- Histogramdan teorik normalize genlik ---
    A_hist = 1 / (σ_hist * np.sqrt(2 * np.pi))

    # === Çizimler ===

    plt.plot(centers, gauss_func(centers, A_hist, μ_hist, σ_hist),
             color='black', lw=2, label=f"Toplam ROI Histogramı\nμh={μ_hist:.4f}, σh={σ_hist:.4f}, Ah={A_hist:.4f}")
    plt.plot(centers, gauss_func(centers, A_fit, μ_fit, σ_fit),
             color='red', lw=2, label=f"Fit Gauss\nμf={μ_fit:.4f}, σf={σ_fit:.4f}, Af={A_fit:.4f}")

    plt.title(f"Toplam ROI Dağılımı (Normalize Edilmiş Olasılık Yoğunluğu): {filename}")
    plt.xlabel("Yoğunluk Değeri (Ic)")
    plt.ylabel("Olasılık Yoğunluğu (Normalize)")
    plt.legend(fontsize=7, ncol=2)
    plt.grid(alpha=0.3)
    plt.show()

    # === Excel özet ===
    summary_rows = [
        {"ROI": "GENEL_HISTOGRAM_GAUSS", "Mean": μ_hist, "Std": σ_hist, "Amplitude": A_hist},
        {"ROI": "GENEL_FIT_GAUSS", "Mean": μ_fit, "Std": σ_fit, "Amplitude": A_fit},
    ]
    roi_list.extend(summary_rows)

    return roi_list


if __name__ == "__main__":
    # === Ayarlar ===
    save_excel = False  # 👉 True yaparsan Excel'e kaydeder, False yaparsan sadece ekranda gösterir.

    datasets = sorted([f for f in os.listdir(folder_path) if f.endswith(".fits")])
    print("ANALİZ BAŞLADI.")

    if save_excel:
        excel_path = os.path.join(folder_path, "roi_statistics5.xlsx")
        writer = pd.ExcelWriter(excel_path, engine='openpyxl')

    for filename in datasets:
        print(f"\nİşleniyor: {filename}")
        roi_info = visualize_fits_with_overlays(filename, show=True)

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

