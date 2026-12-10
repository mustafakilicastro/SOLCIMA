import numpy as np


def pixel_to_hgs_safe(x_pix, y_pix, xc=2048, yc=2048, rsun_arcsec=960,
                      b0_deg=5.19, l0_deg=10.0):
    """
    Piksel (x_pix, y_pix) -> Heliographic Stonyhurst (lon, lat)
    Güvenli: disk dışındaki noktalar için nan üretmez.
    """
    x = x_pix - xc
    y = y_pix - yc
    r2 = x ** 2 + y ** 2
    rsun2 = rsun_arcsec ** 2

    # Disk dışı noktalar için normalize
    if r2 >= rsun2:
        scale = rsun_arcsec / np.sqrt(r2)
        x *= scale
        y *= scale

    # Disk içi noktalar için trigonometrik dönüşüm
    rho = np.sqrt(x ** 2 + y ** 2) / rsun_arcsec
    r = np.arcsin(rho)

    # Latitude
    lat = np.arcsin(np.sin(np.deg2rad(b0_deg)) * np.cos(r) + (y / np.sqrt(x ** 2 + y ** 2)) * np.sin(r) * np.cos(
        np.deg2rad(b0_deg)))
    # Longitude
    lon = l0_deg + np.rad2deg(np.arctan2(x, np.sqrt(rsun_arcsec ** 2 - x ** 2 - y ** 2)))

    return lon, np.rad2deg(lat)


# Örnek kullanım
lon, lat = pixel_to_hgs_safe(1247, 37)
print(f"Stonyhurst Longitude: {lon:.2f}")
print(f"Stonyhurst Latitude: {lat:.2f}")
