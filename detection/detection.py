from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from scipy.ndimage import label

from config import HEADER_INFO, MARGIN, MIN_MICROHEM
from roi_threshold import optimum_threshold_roi
from calculation import spot_area_microhem_sphere




def get_rsun_obs_pix(header):
    rsun_obs = header["RSUN_OBS"]
    cdelt1 = header.get("CDELT1", 1.0)
    cdelt2 = header.get("CDELT2", 1.0)

    if cdelt1 == cdelt2:
        rsun_obs_pix = rsun_obs / cdelt1
    else:
        rsun_obs_pix = rsun_obs / ((cdelt1 + cdelt2) / 2)

    return rsun_obs_pix

def solar_disk(data, rsun_obs_pix, header, margin=MARGIN):
    y, x = np.indices(data.shape)
    x_center = header["CRPIX1"]
    y_center = header["CRPIX2"]
    distance = np.sqrt(((x - x_center) ** 2) + ((y - y_center) ** 2))
    masked_data = data.copy()
    masked_data[distance > (rsun_obs_pix - margin)] = np.nan
    return masked_data



def detect_sunspots_basic(masked_data, threshold=None):

    if threshold is None:
        threshold = 0.92
        print("Threshold value: default = 0.92")

    spot_mask = np.zeros_like(masked_data, dtype=bool)
    valid = ~np.isnan(masked_data)
    spot_mask[valid] = masked_data[valid] < threshold

    labeled_spots, num_spots = label(spot_mask)
    print(f"Threshold = {threshold:.8f}  -> Spot count = {num_spots}")

    return spot_mask, labeled_spots, num_spots




def filter_small_spots(spot_mask, labeled, header, margin=MARGIN, min_microhem=MIN_MICROHEM):
    """
    Spot maskeden çok küçük alanları çıkarır.
    min_microhem: microhem cinsinden eşik

    Returns
    -------
    filtered_mask : np.ndarray
        Sadece yeterince büyük spotları içeren mask
    new_labeled : np.ndarray
        Yeniden label edilmiş mask
    nspots : int
        Filtrelenmiş spot sayısı
    """
    num_labels = labeled.max()
    if num_labels == 0:
        return spot_mask, labeled, 0

    # 🔹 Tüm piksellerin microhem değerlerini tek seferde hesapla
    microhem_map = spot_area_microhem_sphere(
        np.ones_like(spot_mask, dtype=bool), header, margin=MARGIN, return_map=True
    )

    # 🔹 Her label'ın toplam microhem değerini hızlıca hesapla
    area_per_label = np.bincount(labeled.ravel(), weights=microhem_map.ravel())
    area_per_label = area_per_label[1:]  # label=0 boş alan

    # 🔹 Min microhem eşik değerine göre label seç
    keep_labels = np.nonzero(area_per_label >= min_microhem)[0] + 1

    # 🔹 Yeni maskeyi oluştur
    filtered_mask = np.isin(labeled, keep_labels)

    # 🔹 Yeniden label oluştur
    new_labeled, nspots = label(filtered_mask)

    return filtered_mask, new_labeled, nspots


import numpy as np
from scipy.ndimage import binary_dilation

def magnetic_field_filter(mask, labels, nspots, B_total, B_threshold=750):
    """
    Güneş lekesi maskesini manyetik alan kriterine göre filtreler.

    Parametreler:
    ------------
    mask : 2D bool array
        Orijinal (kırmızı) sunspot maskesi

    labels : 2D int array
        Her spot için etiketlenmiş array

    nspots : int
        Toplam spot sayısı

    B_total : 2D float array
        Toplam manyetik alan haritası

    B_threshold : float
        Manyetik alan eşik değeri (Gauss)

    Returns:
    --------
    filtered_mask : 2D bool array
        Manyetik filtre uygulanmış yeni mask
    filtered_labels : 2D int array
        Güncellenmiş label map
    new_nspots : int
        Filtre sonrası spot sayısı
    """

    filtered_mask = np.zeros_like(mask, dtype=bool)

    scale_factor = np.sqrt(2)
    iterations = int(np.ceil(scale_factor * 2))

    new_label_map = np.zeros_like(labels)
    new_label = 1

    for s in range(1, nspots + 1):

        spot_mask = labels == s

        if not np.any(spot_mask):
            continue

        # ============================
        # %50 genişletilmiş alan (mavi)
        # ============================
        expanded = binary_dilation(spot_mask, iterations=iterations)

        # ============================
        # Manyetik alan kontrolü
        # ============================
        B_inside = B_total[expanded]

        # Eğer genişletilmiş bölgede güçlü alan varsa
        if np.any(B_inside > B_threshold):

            # spotu koru
            filtered_mask |= spot_mask
            new_label_map[spot_mask] = new_label
            new_label += 1

        # else: spot tamamen elenir

    new_nspots = new_label - 1

    return filtered_mask, new_label_map, new_nspots
