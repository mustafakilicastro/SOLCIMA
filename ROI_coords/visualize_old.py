import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

def plot_spots_overlay_2x2(data, labeled_full, spot_mask_full, labeled_filtered, spot_mask_filtered):
    """
    2x2 görselleştirme:
    [1] Tüm spotlar daireler
    [2] Tüm spot mask overlay
    [3] Filtrelenmiş spotlar daireler
    [4] Filtrelenmiş spot mask overlay
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # -------- 1: All spots daireler --------
    ax = axes[0, 0]
    ax.imshow(data, cmap='gray', origin='lower')
    ax.set_title("All Spots (Daireler)")
    num_labels = labeled_full.max()
    for label_id in range(1, num_labels + 1):
        ys, xs = np.where(labeled_full == label_id)
        if len(xs) == 0:
            continue
        x_mean = xs.mean()
        y_mean = ys.mean()
        radius = max(xs.max()-xs.min(), ys.max()-ys.min()) * 5
        circ = Circle((x_mean, y_mean), radius, color='red', fill=False, lw=1)
        ax.add_patch(circ)

    # -------- 2: All spots mask overlay --------
    ax = axes[0, 1]
    ax.imshow(data, cmap='gray', origin='lower')
    red_overlay = np.zeros((*data.shape,4))
    red_overlay[...,0] = 1.0
    red_overlay[...,3] = spot_mask_full*1
    ax.imshow(red_overlay, origin='lower')
    ax.set_title("All Spots Mask Overlay")

    # -------- 3: Filtered spots daireler --------
    ax = axes[1, 0]
    ax.imshow(data, cmap='gray', origin='lower')
    ax.set_title("Filtered Spots (Daireler)")
    num_labels = labeled_filtered.max()
    for label_id in range(1, num_labels + 1):
        ys, xs = np.where(labeled_filtered == label_id)
        if len(xs) == 0:
            continue
        x_mean = xs.mean()
        y_mean = ys.mean()
        radius = max(xs.max()-xs.min(), ys.max()-ys.min()) / 1.25
        circ = Circle((x_mean, y_mean), radius, color='red', fill=False, lw=3)
        ax.add_patch(circ)

    # -------- 4: Filtered spots mask overlay --------
    ax = axes[1, 1]
    ax.imshow(data, cmap='gray', origin='lower')
    red_overlay = np.zeros((*data.shape,4))
    red_overlay[...,0] = 1.0
    red_overlay[...,3] = spot_mask_filtered*1
    ax.imshow(red_overlay, origin='lower')
    ax.set_title("Filtered Spots Mask Overlay")

    plt.tight_layout()
    plt.show()
