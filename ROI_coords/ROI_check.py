import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from open_data import load_fits

folder_path = "Deneme"

def visualize_fits_with_overlays(filename, folder_path=folder_path, roi_size=200, spacing=100, show=True, save_path=None):
    """
    FITS dosyasını yükler, görüntüler ve 33 ROI (bölge) overlay ekler.
    ROI yerleşimi: 2-5-6-7-6-5-2 dizilimi + ROI_new grupları.
    Her ROI’nin x_min, x_max, y_min, y_max koordinatlarını yazdırır.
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

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(
        data, origin='lower', cmap='gray',
        vmin=np.nanpercentile(data, 0),
        vmax=np.nanpercentile(data, 100)
    )

    ax.set_title(f"FITS Görseli: {filename}", fontsize=12)
    ax.set_xlabel("X (piksel)")
    ax.set_ylabel("Y (piksel)")

    # === Güneş diski çemberi ===
    circle = Circle((center_x, center_y), r_pixel, color='red', fill=False, linewidth=1.5)
    ax.add_patch(circle)

    roi_coords = []

    # === 1) Ana yapı: 2-5-6-7-6-5-2 ROI dizilimi ===
    pattern = [2, 5, 6, 7, 6, 5, 2]
    vertical_spacing = roi_size * 2 + spacing
    start_y = center_y + 3 * vertical_spacing  # üstteki ilk satır

    for row, count in enumerate(pattern):
        y_shift = start_y - row * vertical_spacing
        x_offset = (count - 1) * (roi_size * 2 + spacing) / 2
        for j in range(count):
            x_shift = center_x - x_offset + j * (roi_size * 2 + spacing)
            roi_coords.append((x_shift, y_shift))

    # === 2) ROI_new ve çevresi ===
    roi_new_x = center_x - 250
    roi_new_y = center_y + 500
    roi_coords.append((roi_new_x, roi_new_y))  # ROI_new

    # ROI_new'in soluna 2 tane (100 piksel boşlukla)
    for i in range(1, 3):
        roi_coords.append((roi_new_x - i * (roi_size * 2 + 100), roi_new_y))

    # Sağ simetri (center_x göre)
    roi_coords += [(2 * center_x - x, y) for (x, y) in roi_coords[-3:]]

    # Alt simetri (center_y göre)
    roi_coords += [(x, 2 * center_y - y) for (x, y) in roi_coords[-6:]]

    # === 3) Ek ROI grubu (4 ROI, ROI_new'den yukarı/aşağı kaydırılmış) ===
    for i in [-1000, 1000]:
        roi_coords.append((roi_new_x, roi_new_y + i))
    # Onların y-simetrileri
    roi_coords += [(x, 2 * center_y - y) for (x, y) in roi_coords[-2:]]

    # === 🔧 Yinelenen ROI koordinatlarını kaldır ===
    unique_roi_coords = []
    tolerance = 1e-6  # floating point karşılaştırması için küçük tolerans
    for (x, y) in roi_coords:
        if not any(abs(x - ux) < tolerance and abs(y - uy) < tolerance for (ux, uy) in unique_roi_coords):
            unique_roi_coords.append((x, y))
    roi_coords = unique_roi_coords

    print(f"{len(roi_coords)} benzersiz ROI eklendi.\n")

    # === ROI koordinatlarını listele ===
    roi_list = []
    for idx, (cx, cy) in enumerate(roi_coords, 1):
        x_min, x_max = cx - roi_size, cx + roi_size
        y_min, y_max = cy - roi_size, cy + roi_size
        roi_list.append((f"ROI_{idx}", x_min, x_max, y_min, y_max))
        print(f"{roi_list[-1][0]}: x_min={x_min:.1f}, x_max={x_max:.1f}, y_min={y_min:.1f}, y_max={y_max:.1f}")

        # ROI'yi çiz
        rect = Rectangle(
            (x_min, y_min),
            roi_size * 2, roi_size * 2,
            linewidth=1.5, edgecolor='black', facecolor='none'
        )
        ax.add_patch(rect)
        ax.text(x_min + 10, y_max - 15, roi_list[-1][0],
                color='yellow', fontsize=7, weight='bold')

    # === Renk çubuğu ===
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Yoğunluk (Ic değerleri)")

    # === Kaydet veya göster ===
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nKaydedildi: {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    # === ROI bilgilerini döndür ===
    return roi_list


if __name__ == "__main__":
    datasets = sorted([f for f in os.listdir(folder_path) if f.endswith(".fits")])
    print("ANALİZ BAŞLADI.")
    for filename in datasets:
        print(f"\nİşleniyor ve gösteriliyor: {filename}")
        roi_info = visualize_fits_with_overlays(filename, show=True)
        print(f"\nToplam {len(roi_info)} ROI koordinatı listelendi.")
