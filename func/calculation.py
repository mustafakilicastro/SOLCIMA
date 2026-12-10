import numpy as np
from config import MARGIN


def spot_area_microhem_sphere(spot_mask, header, margin=MARGIN, return_map=False):
    """
    Piksel alanlarını küresel yüzeye göre düzeltip microhem cinsinden spot alanı hesaplar.
    Sadece R_pix - margin içerisindeki pikseller dikkate alınır.

    Parameters
    ----------
    spot_mask : np.ndarray
        Spot maskesi (True/1 = spot pikseli)
    header : dict
        FITS header (RSUN_OBS, CRPIX1, CRPIX2, CDELT1/2)
    margin : float
        Disk kenarından uzaklık marjı
    return_map : bool
        True ise her pikselin microhem katkısını içeren 2D harita döndürülür
        False ise toplam alan döndürülür
    """
    rsun_obs = header["RSUN_OBS"]
    cdelt1 = header.get("CDELT1", 1.0)
    cdelt2 = header.get("CDELT2", cdelt1)
    cdelt = (cdelt1 + cdelt2) / 2
    rsun_pix = rsun_obs / cdelt

    y_center = header["CRPIX2"]
    x_center = header["CRPIX1"]

    # 2D spatial grid
    shape2d = spot_mask.shape[-2:]
    ys, xs = np.indices(shape2d)

    r_pix = np.sqrt((xs - x_center)**2 + (ys - y_center)**2)
    inside_disk = r_pix <= (rsun_pix - margin)

    # Foreshortening düzeltmesi
    theta = np.zeros_like(r_pix, dtype=float)
    theta[inside_disk] = np.arcsin(r_pix[inside_disk] / rsun_pix)

    pixel_area_factor = np.zeros_like(r_pix, dtype=float)
    pixel_area_factor[inside_disk] = 1 / np.cos(theta[inside_disk])

    # Mikrohem haritası
    disk_area = 2 * np.pi * rsun_pix**2
    microhem_map = pixel_area_factor / disk_area * 1e6

    if return_map:
        return microhem_map

    # Toplam alan
    valid_mask = inside_disk & (spot_mask > 0)
    area_microhem = microhem_map[valid_mask].sum()

    return area_microhem




def spot_area_error(area_microhem, header, rsun_error=0.1, cdelt_error=0.01, mask_error_frac=0.05):
    """
    Microhem alanının yaklaşık hata payını hesaplar.

    area_microhem    : daha önce hesaplanmış microhem alanı
    header           : FITS header (RSUN_OBS ve CDELT1/CDELT2 gereklidir)
    rsun_error       : RSUN_OBS belirsizliği (arcsec)
    cdelt_error      : piksel ölçeği belirsizliği (arcsec/pixel)
    mask_error_frac  : spot mask hatası (ör: 0.05 = %5)
    """
    rsun_obs = header["RSUN_OBS"]
    cdelt1 = header.get("CDELT1", 1.0)
    cdelt2 = header.get("CDELT2", cdelt1)
    cdelt = (cdelt1 + cdelt2) / 2

    # Disk yarıçapından kaynaklı alan hatası
    delta_r_frac = np.sqrt((rsun_error / rsun_obs) ** 2 + (cdelt_error / cdelt) ** 2)
    delta_r_frac *= 2  # alan R^2 ile ters orantılı

    # Mask hatası
    delta_mask_frac = mask_error_frac

    # Toplam hata
    total_frac_error = np.sqrt(delta_r_frac ** 2 + delta_mask_frac ** 2)
    area_error = area_microhem * total_frac_error

    return area_error


import numpy as np
from scipy.ndimage import label

def filter_spots_by_microhem(
    spot_mask,
    header,
    area_threshold=50,
    margin=MARGIN
):
    """
    Her bir spotu label bazında ayırır,
    microhem alanı < area_threshold olanları tutar.
    """
    labeled, nlabels = label(spot_mask)
    small_spot_mask = np.zeros_like(spot_mask, dtype=bool)

    for lab in range(1, nlabels + 1):
        single_spot = (labeled == lab)

        area = spot_area_microhem_sphere(
            single_spot,
            header,
            margin=margin
        )

        if area < area_threshold:
            small_spot_mask |= single_spot

    return small_spot_mask




