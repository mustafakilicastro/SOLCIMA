import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from scipy.optimize import curve_fit


# ===============================
# ROI Hesaplama + FILTRELEME
# ===============================
def optimum_threshold_roi(data, header, filename=None, roi_size=50, spacing=25,
                          bin_method="fd", show=False):

    center_x = header.get("CRPIX1", np.nan)
    center_y = header.get("CRPIX2", np.nan)

    rsun_obs = header.get("RSUN_OBS", np.nan)

    cdelt = (header.get("CDELT1", 1.0) + header.get("CDELT2", 1.0)) / 2
    r_pixel = rsun_obs / cdelt

    # ===============================
    # ROI koordinatları
    # ===============================
    roi_coords = []
    pattern = [2, 5, 6, 7, 6, 5, 2]

    vertical_spacing = roi_size * 2 + spacing
    start_y = center_y + 3 * vertical_spacing

    for row, count in enumerate(pattern):
        y_shift = start_y - row * vertical_spacing
        x_offset = (count - 1) * (roi_size * 2 + spacing) / 2

        for j in range(count):
            x_shift = center_x - x_offset + j * (roi_size * 2 + spacing)
            roi_coords.append((x_shift, y_shift))

    print(f"{len(roi_coords)} ROI oluşturuldu.\n")

    roi_list = []

    def gauss_func(x, A, μ, σ):
        return A * np.exp(-0.5 * ((x - μ) / σ) ** 2)

    # ===============================
    # ROI hesaplama
    # ===============================
    for idx, (cx, cy) in enumerate(roi_coords, 1):

        x_min = int(cx - roi_size)
        x_max = int(cx + roi_size)
        y_min = int(cy - roi_size)
        y_max = int(cy + roi_size)

        roi_data = data[y_min:y_max, x_min:x_max].flatten()
        roi_data = roi_data[~np.isnan(roi_data)]

        if roi_data.size == 0:
            continue

        mean_val = np.nanmean(roi_data)
        sigma_val = np.nanstd(roi_data)

        # ===============================
        # BIN HESABI
        # ===============================
        if bin_method == "fd":
            q25, q75 = np.percentile(roi_data, [25, 75])
            iqr = q75 - q25
            n = len(roi_data)

            bin_width = 2 * iqr / (n ** (1/3)) if iqr > 0 else 1e-6

            bin_count = int(np.ceil(
                (np.nanmax(roi_data) - np.nanmin(roi_data)) / bin_width))

            bin_count = max(10, min(bin_count, 500))
        else:
            bin_count = 50

        hist_y, hist_x = np.histogram(roi_data, bins=bin_count, density=True)
        centers = (hist_x[:-1] + hist_x[1:]) / 2

        try:
            popt, _ = curve_fit(
                gauss_func,
                centers,
                hist_y,
                p0=[np.max(hist_y), mean_val, sigma_val]
            )
            μ_fit, σ_fit = popt[1], popt[2]
        except RuntimeError:
            μ_fit, σ_fit = np.nan, np.nan

        roi_list.append({
            "ROI": f"ROI_{idx}",
            "Fit_Mean": μ_fit,
            "Fit_Sigma": σ_fit,
            "x_min": x_min,
            "y_min": y_min,
            "bin_count": bin_count
        })

    # ===============================
    # BIN İSTATİSTİĞİ → FİLTRE
    # ===============================
    bin_counts = [r["bin_count"] for r in roi_list]

    mean_bins = np.mean(bin_counts)
    std_bins = np.std(bin_counts)
    threshold_high = mean_bins - 0.25 * std_bins

    print("=== BIN İSTATİSTİKLERİ ===")
    print(f"Ortalama : {mean_bins:.2f}")
    print(f"Std      : {std_bins:.2f}")
    print(f"Threshold: {threshold_high:.2f}\n")

    filtered_roi_list = []

    for roi in roi_list:
        if roi["bin_count"] > threshold_high:
            roi["removed"] = True
        else:
            roi["removed"] = False
            filtered_roi_list.append(roi)

    print(f"Çıkarılan ROI: {len(roi_list) - len(filtered_roi_list)}")
    print(f"Kalan ROI   : {len(filtered_roi_list)}\n")

    # ===============================
    # GLOBAL GAUSS (TEMİZ ROI)
    # ===============================
    params = np.array([(r["Fit_Mean"], r["Fit_Sigma"]) for r in filtered_roi_list])

    μ_global = np.nanmean(params[:, 0])
    σ_global = np.nanmean(params[:, 1])

    filtered_roi_list.append({
        "ROI": "GLOBAL_GAUSS",
        "Fit_Mean": μ_global,
        "Fit_Sigma": σ_global
    })

    return roi_list, filtered_roi_list, σ_global


# ===============================
# GÖRSELLEŞTİRME
# ===============================
def visualize_fits_with_overlays(data, header, roi_list, filtered_roi_list,
                                 filename=None, roi_size=50, show=True):

    center_x = header.get("CRPIX1", np.nan)
    center_y = header.get("CRPIX2", np.nan)

    rsun_obs = header.get("RSUN_OBS", np.nan)
    cdelt = (header.get("CDELT1", 1.0) + header.get("CDELT2", 1.0)) / 2
    r_pixel = rsun_obs / cdelt

    # ===============================
    # IMAGE
    # ===============================
    fig, ax = plt.subplots(figsize=(10, 9))

    im = ax.imshow(data, origin='lower', cmap='gray',
                   vmin=np.nanpercentile(data, 0),
                   vmax=np.nanpercentile(data, 100))

    circle = Circle((center_x, center_y), r_pixel,
                    color='red', fill=False, linewidth=1.5)
    ax.add_patch(circle)

    for roi in roi_list:
        if roi["ROI"] == "GLOBAL_GAUSS":
            continue

        color = 'green' if not roi.get("removed", False) else 'red'

        rect = Rectangle(
            (roi["x_min"], roi["y_min"]),
            roi_size * 2,
            roi_size * 2,
            edgecolor=color,
            facecolor='none',
            linewidth=1.2
        )

        ax.add_patch(rect)

    plt.colorbar(im, ax=ax)

    if show:
        plt.show()

    # ===============================
    # HISTOGRAM (SADECE TEMİZ ROI)
    # ===============================
    fig2, ax2 = plt.subplots(figsize=(10, 6))

    def gauss_func(x, A, μ, σ):
        return A * np.exp(-0.5 * ((x - μ) / σ) ** 2)

    μ_global = next((r["Fit_Mean"] for r in filtered_roi_list if r["ROI"] == "GLOBAL_GAUSS"), np.nan)
    σ_global = next((r["Fit_Sigma"] for r in filtered_roi_list if r["ROI"] == "GLOBAL_GAUSS"), np.nan)

    A_global = 1 / (σ_global * np.sqrt(2 * np.pi))

    for roi in filtered_roi_list:

        if roi["ROI"] == "GLOBAL_GAUSS":
            continue

        roi_data = data[
            roi["y_min"]:roi["y_min"] + roi_size * 2,
            roi["x_min"]:roi["x_min"] + roi_size * 2
        ].flatten()

        roi_data = roi_data[~np.isnan(roi_data)]

        bins = roi["bin_count"]

        hist_y, hist_x = np.histogram(roi_data, bins=bins, density=True)
        centers = (hist_x[:-1] + hist_x[1:]) / 2

        ax2.plot(
            centers,
            hist_y,
            alpha=0.25,
            lw=0.7,
            label=f"{roi['ROI']} (bins={bins})"
        )

    x_vals = np.linspace(np.nanmin(data), np.nanmax(data), 1000)

    ax2.plot(
        x_vals,
        gauss_func(x_vals, A_global, μ_global, σ_global),
        color='red',
        lw=2.2,
        label=f"Global Gauss Fit\nμ={μ_global:.4f}, σ={σ_global:.4f}"
    )

    ax2.set_title(f"Filtered ROI Histogram: {filename}")
    ax2.set_xlabel("Ic")
    ax2.set_ylabel("PDF")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7, ncol=3)

    if show:
        plt.show()