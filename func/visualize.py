import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

def plot_spots_overlay_2x2(data, labeled_full, spot_mask_full, labeled_filtered, spot_mask_filtered):
    """
    2x2 görselleştirme:

    [3] Filtrelenmiş spotlar daireler
    [4] Filtrelenmiş spot mask overlay
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 9))

    # -------- 3: Filtered spots daireler --------
    ax = axes[0]
    ax.imshow(data, cmap='gray', origin='lower')
    ax.set_title("Filtered Spots (Daireler)")

    num_labels = labeled_filtered.max()
    print(f"Çizilecek halka (filtered spot) sayısı: {num_labels}")
    for label_id in range(1, num_labels + 1):
        ys, xs = np.where(labeled_filtered == label_id)
        if len(xs) == 0:
            continue
        x_mean = xs.mean()
        y_mean = ys.mean()
        computed_radius  = max(xs.max()-xs.min(), ys.max()-ys.min()) / 1.25
        radius = max(computed_radius, 5)
        circ = Circle((x_mean, y_mean), radius, color='red', fill=False, lw=3)
        ax.add_patch(circ)

    # -------- 4: Filtered spots mask overlay --------
    ax = axes[1]
    ax.imshow(data, cmap='gray', origin='lower')
    red_overlay = np.zeros((*data.shape,4))
    red_overlay[...,0] = 1.0
    red_overlay[...,3] = spot_mask_filtered*1
    ax.imshow(red_overlay, origin='lower')
    ax.set_title("Filtered Spots Mask Overlay")

    plt.tight_layout()
    plt.show()


"""

def plot_filtered_spots_ic_vs_b(ic_data, b_data, spot_mask_filtered, filename_ic, filename_b, header_ic, r_pixel):
    
    #Veri orijinal değerleriyle gösterilir, spotların etrafı contour ile kırmızı çizgi yapılır.
    #Çember referans olarak header ve r_pixel kullanılır.
    #X/Y ekseninde simetri sağlanır.
    

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Circle

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    # Orijinal merkez koordinatları
    x_center = header_ic.get("CRPIX1", ic_data.shape[1]/2)
    y_center = header_ic.get("CRPIX2", ic_data.shape[0]/2)

    # X/Y ekseninde simetri
    ic_display_flipped = np.flipud(np.fliplr(ic_data))
    b_display_flipped = np.flipud(np.fliplr(b_data))
    spot_flipped = np.flipud(np.fliplr(spot_mask_filtered))

    # -------- 1: IC veri --------
    ax = axes[0]
    ax.imshow(ic_display_flipped, cmap='gray', origin='lower')
    ax.set_title(f"Filtered Spots - {filename_ic}")

    # Spotları contour ile çiz (tüm spot alanı kırmızı çerçeve)
    ax.contour(spot_flipped, levels=[0.5], colors='red', linewidths=1)

    # Referans çemberi
    x_center_flipped = ic_data.shape[1] - x_center
    y_center_flipped = ic_data.shape[0] - y_center
    circ = Circle((x_center_flipped, y_center_flipped), r_pixel, color='blue', fill=False, lw=1)
    ax.add_patch(circ)

    # -------- 2: B veri --------
    ax = axes[1]
    ax.imshow(b_display_flipped, cmap='RdBu_r', origin='lower')
    ax.set_title(f"Filtered Spots Overlay - {filename_b}")

    # Spotları contour ile çiz
    ax.contour(spot_flipped, levels=[0.5], colors='red', linewidths=1)

    # Referans çemberi
    circ_b = Circle((x_center_flipped, y_center_flipped), r_pixel, color='blue', fill=False, lw=1)
    ax.add_patch(circ_b)

    plt.tight_layout()
    plt.show()

"""

"""
def plot_filtered_spots_ic_vs_b(ic_data, b_data, spot_mask_filtered, umbra_mask,
                                filename_ic, filename_b, header_ic, r_pixel):
   

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Circle

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    # Orijinal merkez koordinatları
    x_center = header_ic.get("CRPIX1", ic_data.shape[1] / 2)
    y_center = header_ic.get("CRPIX2", ic_data.shape[0] / 2)

    # X/Y ekseninde simetri
    ic_display_flipped = np.flipud(np.fliplr(ic_data))
    b_display_flipped = np.flipud(np.fliplr(b_data))
    spot_flipped = np.flipud(np.fliplr(spot_mask_filtered))
    umbra_flipped = np.flipud(np.fliplr(umbra_mask))

    # Flipped center
    x_center_flipped = ic_data.shape[1] - x_center
    y_center_flipped = ic_data.shape[0] - y_center

    # ------------------------------------------------------------
    # 1) IC Görüntüsü
    # ------------------------------------------------------------
    ax = axes[0]
    ax.imshow(ic_display_flipped, cmap='gray', origin='lower')
    ax.set_title(f"Filtered Spots + Umbra - {filename_ic}")

    # Spot dış konturu (kırmızı)
    ax.contour(spot_flipped, levels=[0.5], colors='red', linewidths=1)

    # Umbra konturu (sarı)
    ax.contour(umbra_flipped, levels=[0.5], colors='yellow', linewidths=1)

    # Referans çember
    circ = Circle((x_center_flipped, y_center_flipped), r_pixel,
                  color='blue', fill=False, lw=1)
    ax.add_patch(circ)

    # ------------------------------------------------------------
    # 2) B Görüntüsü
    # ------------------------------------------------------------
    ax = axes[1]
    ax.imshow(b_display_flipped, cmap='RdBu_r', origin='lower')
    ax.set_title(f"Filtered Spots + Umbra Overlay - {filename_b}")

    # Spot dış konturu (kırmızı)
    ax.contour(spot_flipped, levels=[0.5], colors='red', linewidths=1)

    # Umbra konturu (sarı)
    ax.contour(umbra_flipped, levels=[0.5], colors='yellow', linewidths=1)

    # Referans çember
    circ_b = Circle((x_center_flipped, y_center_flipped), r_pixel,
                    color='blue', fill=False, lw=1)
    ax.add_patch(circ_b)

    plt.tight_layout()
    plt.show()
"""


def plot_filtered_spots_ic_vs_b_with_gmm(
        ic_data, data_br, data_bp, data_bt,
        spot_mask_filtered, umbra_mask_all, umbra_mask_gamma_small,
        filename_ic, filename_b2ptr,
        header_ic, r_pixel):

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Circle

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # -----------------------------
    # Üst satır: IC ve B görüntüsü
    # -----------------------------
    x_center = header_ic.get("CRPIX1", ic_data.shape[1] / 2)
    y_center = header_ic.get("CRPIX2", ic_data.shape[0] / 2)

    ic_flipped = np.flipud(np.fliplr(ic_data))
    br_flipped = np.flipud(np.fliplr(data_br))
    bp_flipped = np.flipud(np.fliplr(data_bp))
    bt_flipped = np.flipud(np.fliplr(data_bt))

    data_horizontal = np.sqrt(bp_flipped ** 2 + bt_flipped ** 2)

    data_gamma = np.degrees(np.arctan2(data_horizontal, br_flipped))

    spot_flip = np.flipud(np.fliplr(spot_mask_filtered))
    umb_all_flip = np.flipud(np.fliplr(umbra_mask_all))
    umb_gamma_small_flip = np.flipud(np.fliplr(umbra_mask_gamma_small))


    x_center_f = ic_data.shape[1] - x_center
    y_center_f = ic_data.shape[0] - y_center

    # --- IC görüntüsü umbra_ic ---
    ax = axes[0, 0]
    ax.imshow(ic_flipped, cmap='gray', origin='lower')
    ax.contour(spot_flip, [0.5], colors='red')
    ax.contour(umb_all_flip, [0.5], colors='yellow')
    ax.add_patch(Circle((x_center_f, y_center_f), r_pixel, fill=False, color='blue'))
    ax.set_title(f"IC Filtered + Umbra - {filename_ic}")

    # --- B görüntüsü umbra_ic ---
    ax = axes[0, 1]
    ax.imshow(data_gamma, cmap='RdBu_r', origin='lower')
    ax.contour(spot_flip, [0.5], colors='red')
    ax.contour(umb_all_flip, [0.5], colors='yellow')
    ax.add_patch(Circle((x_center_f, y_center_f), r_pixel, fill=False, color='blue'))
    ax.set_title(f"B Filtered + Umbra - {filename_b2ptr}")

    # ------------------------------------
    # 2. satır: IC ve B GMM histogramları
    # ------------------------------------
    # --- IC görüntüsü umbra_B ---
    ax = axes[1, 0]
    ax.imshow(ic_flipped, cmap='gray', origin='lower')
    ax.contour(spot_flip, [0.5], colors='red')
    ax.contour(umb_all_flip, [0.5], colors='yellow')
    ax.contour(umb_gamma_small_flip, [0.5], colors='yellow')
    ax.add_patch(Circle((x_center_f, y_center_f), r_pixel, fill=False, color='blue'))
    ax.set_title(f"IC Filtered + Umbra - {filename_ic}")

    # --- B görüntüsü umbra_B ---
    ax = axes[1, 1]
    ax.imshow(data_gamma, cmap='RdBu_r', origin='lower')
    ax.contour(spot_flip, [0.5], colors='red')
    ax.contour(umb_all_flip, [0.5], colors='yellow')
    ax.contour(umb_gamma_small_flip, [0.5], colors='yellow')
    ax.add_patch(Circle((x_center_f, y_center_f), r_pixel, fill=False, color='blue'))
    ax.set_title(f"B Filtered + Umbra - {filename_b2ptr}")

    plt.tight_layout()
    plt.show()









"""
def plot_gmm_ic_vs_b(data_ic, data_br, data_bp, data_bt, filtered_mask, gmm_ic, gmm_gamma):
    
    #IC ve B verileri için GMM histogram + PDF grafiklerini
    #1. sütun: IC GMM
    #2. sütun: B GMM 
    #olarak yan yana çizer.
    

    # Spot piksel değerleri
    ic_pixels = data_ic[filtered_mask].reshape(-1, 1)
    br_pixels = data_br[filtered_mask].reshape(-1, 1)
    bp_pixels = np.abs(data_bp[filtered_mask].reshape(-1, 1))
    bt_pixels = np.abs(data_bt[filtered_mask].reshape(-1, 1))


    data_horizontal = np.sqrt(bp_pixels ** 2 + bt_pixels ** 2)

    gamma = np.degrees(np.arctan2(data_horizontal, br_pixels))

    # X aralıkları
    xs_ic = np.linspace(float(ic_pixels.min()), float(ic_pixels.max()), 500)
    xs_gamma = np.linspace(float(gamma.min()), float(gamma.max()), 500)

    # Log probability → PDF
    pdf_ic = np.exp(gmm_ic.score_samples(xs_ic.reshape(-1, 1)))
    pdf_gamma = np.exp(gmm_gamma.score_samples(xs_gamma.reshape(-1, 1)))

    # Grafik alanı
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --------------------------------------------------
    # IC PANELO
    # --------------------------------------------------
    ax = axes[0]
    ax.hist(ic_pixels, bins=200, density=True, alpha=0.4, label="IC Histogram")
    ax.plot(xs_ic, pdf_ic, label="IC GMM PDF", linewidth=2)

    # IC bileşenleri
    means_ic = gmm_ic.means_.flatten()
    order_ic = np.argsort(means_ic)
    cov_ic = gmm_ic.covariances_[order_ic]
    weights_ic = gmm_ic.weights_[order_ic]

    for i in range(len(means_ic)):
        mean = float(means_ic[order_ic][i])
        var = float(cov_ic[i])
        weight = float(weights_ic[i])

        comp_pdf = weight * (1 / np.sqrt(2 * np.pi * var)) * np.exp(-(xs_ic - mean)**2 / (2 * var))
        ax.plot(xs_ic, comp_pdf, '--', label=f"IC Bileşen {i+1}")

    ax.set_title("IC GMM Histogram + PDF")
    ax.legend()

    # --------------------------------------------------
    # B PANELO
    # --------------------------------------------------
    ax = axes[1]
    ax.hist(gamma, bins=200, density=True, alpha=0.4, label="B Histogram")
    ax.plot(xs_gamma, pdf_gamma, label="B GMM PDF", linewidth=2)

    # B bileşenleri
    means_gamma = gmm_gamma.means_.flatten()
    order_gamma = np.argsort(means_gamma)
    cov_gamma = gmm_gamma.covariances_[order_gamma]
    weights_gamma = gmm_gamma.weights_[order_gamma]

    for i in range(len(means_gamma)):
        mean = float(means_gamma[order_gamma][i])
        var = float(cov_gamma[i])
        weight = float(weights_gamma[i])

        comp_pdf = weight * (1 / np.sqrt(2 * np.pi * var)) * np.exp(-(xs_gamma - mean)**2 / (2 * var))
        ax.plot(xs_gamma, comp_pdf, '--', label=f"B Bileşen {i+1}")

    ax.set_title("B GMM Histogram + PDF")
    ax.legend()

    plt.tight_layout()
    plt.show()
"""

def plot_gmm_ic_vs_b(data_ic, data_br, data_bp, data_bt, filtered_mask, gmm_ic, gmm_gamma):
    """
    IC ve B verileri için GMM histogram + PDF grafiklerini
    1. sütun: IC GMM
    2. sütun: B GMM
    olarak yan yana çizer.
    """

    # Spot piksel değerleri
    ic_pixels = data_ic[filtered_mask].reshape(-1, 1)
    br_pixels = data_br[filtered_mask].reshape(-1, 1)
    bp_pixels = np.abs(data_bp[filtered_mask].reshape(-1, 1))
    bt_pixels = np.abs(data_bt[filtered_mask].reshape(-1, 1))

    data_horizontal = np.sqrt(bp_pixels ** 2 + bt_pixels ** 2)
    gamma = np.degrees(np.arctan2(data_horizontal, br_pixels))

    # X aralıkları
    xs_ic = np.linspace(float(ic_pixels.min()), float(ic_pixels.max()), 500)
    xs_gamma = np.linspace(float(gamma.min()), float(gamma.max()), 500)

    # Log probability → PDF
    pdf_ic = np.exp(gmm_ic.score_samples(xs_ic.reshape(-1, 1)))
    pdf_gamma = np.exp(gmm_gamma.score_samples(xs_gamma.reshape(-1, 1)))

    # Grafik alanı
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --------------------------------------------------
    # IC PANELİ
    # --------------------------------------------------
    ax = axes[0]
    ax.hist(ic_pixels, bins=200, density=True, alpha=0.4, label="IC Histogram")
    ax.plot(xs_ic, pdf_ic, label="IC GMM PDF", linewidth=2)

    # IC bileşenleri
    means_ic = gmm_ic.means_.flatten()
    order_ic = np.argsort(means_ic)
    cov_ic = gmm_ic.covariances_[order_ic]
    weights_ic = gmm_ic.weights_[order_ic]

    for i in range(len(means_ic)):
        mean = float(means_ic[order_ic][i])
        var = float(cov_ic[i])
        weight = float(weights_ic[i])

        comp_pdf = weight * (1 / np.sqrt(2 * np.pi * var)) * np.exp(-(xs_ic - mean)**2 / (2 * var))
        ax.plot(xs_ic, comp_pdf, '--', label=f"IC Bileşen {i+1}")

    ax.set_title("IC GMM Histogram + PDF")
    ax.legend()

    # --------------------------------------------------
    # B PANELİ
    # --------------------------------------------------
    ax = axes[1]
    ax.hist(gamma, bins=200, density=True, alpha=0.4, label="B Histogram")
    ax.plot(xs_gamma, pdf_gamma, label="B GMM PDF", linewidth=2)

    # B bileşenleri
    means_gamma = gmm_gamma.means_.flatten()
    order_gamma = np.argsort(means_gamma)
    cov_gamma = gmm_gamma.covariances_[order_gamma]
    weights_gamma = gmm_gamma.weights_[order_gamma]

    for i in range(len(means_gamma)):
        mean = float(means_gamma[order_gamma][i])
        var = float(cov_gamma[i])
        weight = float(weights_gamma[i])

        comp_pdf = weight * (1 / np.sqrt(2 * np.pi * var)) * np.exp(-(xs_gamma - mean)**2 / (2 * var))
        ax.plot(xs_gamma, comp_pdf, '--', label=f"B Bileşen {i+1}")

    # --------------------------------------------------
    # BURADA: cut1, cut2, cut3 dikey çizgileri ekleniyor
    # --------------------------------------------------
    if hasattr(gmm_gamma, "cut1"):
        ax.axvline(gmm_gamma.cut1, color='k', linestyle='--', linewidth=1.5, label=f"cut1 = {gmm_gamma.cut1:.1f}")

    if hasattr(gmm_gamma, "cut2"):
        ax.axvline(gmm_gamma.cut2, color='k', linestyle='--', linewidth=1.5, label=f"cut2 = {gmm_gamma.cut2:.1f}")

    if hasattr(gmm_gamma, "cut3"):
        ax.axvline(gmm_gamma.cut3, color='k', linestyle='--', linewidth=1.5, label=f"cut3 = {gmm_gamma.cut3:.1f}")

    ax.set_title("B GMM Histogram + PDF")
    ax.legend()

    plt.tight_layout()
    plt.show()
