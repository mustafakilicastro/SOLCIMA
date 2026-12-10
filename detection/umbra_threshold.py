import numpy as np
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt


def compute_umbra_threshold_ic(data_ic, filtered_mask, n_components=2, show=False):
    """
    Güneş lekesindeki gerçek piksellerin intensity dağılımına Gaussian Mixture Model (GMM)
    fit ederek umbra eşik değerini belirler.

    Parametreler
    ------------
    data_ic : ndarray
        IC intensity görüntüsü
    filtered_mask : ndarray (bool)
        Filtrelenmiş güneş lekesi maskesi (True olan yerler gerçek leke)
    n_components : int
        GMM bileşen sayısı (default=2 → umbra + penumbra)
    show : bool
        Histogram + GMM eğrilerini çiz

    Döndürür
    --------
    threshold : float
        Umbra eşik değeri (GMM decision boundary)
    gmm : GaussianMixture
        Eğitilmiş GMM modeli
    """
    # --- Maskeden piksel değerlerini al ---
    spot_pixels = data_ic[filtered_mask].reshape(-1, 1)

    if len(spot_pixels) < 200:
        raise ValueError("Spot piksel sayısı çok az, GMM fit edilemedi.")

    # --- GMM modeli oluştur ---
    gmm_ic = GaussianMixture(n_components=n_components, covariance_type='full', random_state=42)
    gmm_ic.fit(spot_pixels)

    # --- GMM bileşenlerini sırala (karanlık → daha düşük mean) ---
    means = gmm_ic.means_.flatten()
    order = np.argsort(means)
    means = means[order]
    covars = gmm_ic.covariances_[order]
    weights = gmm_ic.weights_[order]

    # --- Decision boundary hesaplama (f(x)=g(x)) ---
    # 2 Gauss bileşeni için kapalı formül (log-likelihood eşitleme)
    mu1, mu2 = means
    s1 = np.sqrt(covars[0]).item()
    s2 = np.sqrt(covars[1]).item()
    w1, w2 = weights


    A = (1/(2*s1**2)) - (1/(2*s2**2))
    B = (mu2/(s2**2)) - (mu1/(s1**2))
    C = (mu1**2/(2*s1**2)) - (mu2**2/(2*s2**2)) + np.log((w2*s1)/(w1*s2))

    roots = np.roots([A, B, C])
    # Umbra threshold spot intensity aralığı içinde olan kök olmalı
    threshold_candidates = roots[np.isreal(roots)].real

    # En mantıklı threshold → iki mean'in arasında kalan değer
    threshold = threshold_candidates[np.argmin(np.abs(threshold_candidates - np.mean([mu1, mu2])))]

    return float(threshold), gmm_ic


"""
def compute_umbra_threshold_gamma(data_br, data_bp, data_bt, filtered_mask, n_components=2):
    
    #B verisi için GMM tabanlı umbra threshold hesaplama (negatif piksel değerleri mutlak alınır)
    
    # --- Piksel değerlerini al ---
    data_br_pixels = data_br[filtered_mask].reshape(-1, 1)
    data_bp_pixels = data_bp[filtered_mask].reshape(-1, 1)
    data_bt_pixels = data_bt[filtered_mask].reshape(-1, 1)

    # --- Negatif yön bilgisini istemiyorsan mutlak değer al ---
    data_br_pixels = data_br_pixels
    data_bp_pixels = np.abs(data_bp_pixels)
    data_bt_pixels = np.abs(data_bt_pixels)


    if len(data_br_pixels) < 50:
        raise ValueError("Br verisi için spot piksel sayısı çok az, GMM fit edilemedi.")
    if len(data_bp_pixels) < 50:
        raise ValueError("Bp verisi için spot piksel sayısı çok az, GMM fit edilemedi.")
    if len(data_bt_pixels) < 50:
        raise ValueError("Bt verisi için spot piksel sayısı çok az, GMM fit edilemedi.")


    data_horizontal = np.sqrt(data_bp_pixels**2 + data_bt_pixels**2)

    gamma = np.degrees(np.arctan2(data_horizontal, data_br_pixels))



    gmm_gamma = GaussianMixture(n_components=n_components, covariance_type='full', random_state=42)
    gmm_gamma.fit(gamma)

    means = gmm_gamma.means_.flatten()
    order = np.argsort(means)
    means = means[order]
    covars = gmm_gamma.covariances_[order]
    weights = gmm_gamma.weights_[order]

    mu1, mu2 = means
    s1 = np.sqrt(covars[0]).item()
    s2 = np.sqrt(covars[1]).item()
    w1, w2 = weights

    A = (1/(2*s1**2)) - (1/(2*s2**2))
    B = (mu2/(s2**2)) - (mu1/(s1**2))
    C = (mu1**2/(2*s1**2)) - (mu2**2/(2*s2**2)) + np.log((w2*s1)/(w1*s2))

    roots = np.roots([A, B, C])
    threshold_candidates = roots[np.isreal(roots)].real
    threshold = threshold_candidates[np.argmin(np.abs(threshold_candidates - np.mean([mu1, mu2])))]

    return float(threshold), gmm_gamma
"""
"""
def compute_umbra_threshold_gamma_4gmm(data_br, data_bp, data_bt, filtered_mask):
   

    # --- Piksel değerleri ---
    data_br_pixels = data_br[filtered_mask].reshape(-1, 1)
    data_bp_pixels = np.abs(data_bp[filtered_mask].reshape(-1, 1))
    data_bt_pixels = np.abs(data_bt[filtered_mask].reshape(-1, 1))

    if len(data_br_pixels) < 50:
        raise ValueError("Br verisi için spot piksel sayısı çok az, GMM fit edilemedi.")
    if len(data_bp_pixels) < 50:
        raise ValueError("Bp verisi için spot piksel sayısı çok az, GMM fit edilemedi.")
    if len(data_bt_pixels) < 50:
        raise ValueError("Bt verisi için spot piksel sayısı çok az, GMM fit edilemedi.")

    # --- Gamma hesapla ---
    data_horizontal = np.sqrt(data_bp_pixels**2 + data_bt_pixels**2)
    gamma = np.degrees(np.arctan2(data_horizontal, data_br_pixels))

    # --- GMM Fit (4 bileşen) ---
    gmm_gamma = GaussianMixture(n_components=4, covariance_type='full', random_state=42)
    gmm_gamma.fit(gamma)

    # --- Parametreleri sırala (mean'e göre) ---
    means = gmm_gamma.means_.flatten()
    order = np.argsort(means)

    means = means[order]
    covars = gmm_gamma.covariances_[order].flatten()
    sigmas = np.sqrt(covars)
    weights = gmm_gamma.weights_[order]

    # -------------------------------------
    #   İki Gauss'un kesim noktasını çözen yardımcı fonksiyon
    # -------------------------------------
    def gaussian_intersection(mu1, sigma1, w1, mu2, sigma2, w2):
        
        A = (1/(2*sigma1**2)) - (1/(2*sigma2**2))
        B = (mu2/(sigma2**2)) - (mu1/(sigma1**2))
        C = (mu1**2/(2*sigma1**2)) - (mu2**2/(2*sigma2**2)) + np.log((w2*sigma1) / (w1*sigma2))

        roots = np.roots([A, B, C])
        roots = roots[np.isreal(roots)].real
        if len(roots) == 0:
            return np.nan
        # En makul kök → iki mean'in ortasına en yakın olan
        return roots[np.argmin(np.abs(roots - (mu1 + mu2)/2))]

    # --- Üç kesim noktası ---
    cut1 = gaussian_intersection(means[0], sigmas[0], weights[0],
                                 means[1], sigmas[1], weights[1])

    cut2 = gaussian_intersection(means[1], sigmas[1], weights[1],
                                 means[2], sigmas[2], weights[2])

    cut3 = gaussian_intersection(means[2], sigmas[2], weights[2],
                                 means[3], sigmas[3], weights[3])
    
    return cut1, cut2, cut3, gmm_gamma
"""


from sklearn.mixture import GaussianMixture
import numpy as np

def compute_umbra_threshold_gamma_4gmm(data_br, data_bp, data_bt, filtered_mask):
    """
    B verisi için GMM tabanlı gamma hesaplama.
    4 komponentli GMM fit edilir ve her bileşenin ortalama değeri döndürülür.
    """

    # --- Piksel değerleri ---
    data_br_pixels = data_br[filtered_mask].reshape(-1, 1)
    data_bp_pixels = np.abs(data_bp[filtered_mask].reshape(-1, 1))
    data_bt_pixels = np.abs(data_bt[filtered_mask].reshape(-1, 1))

    if len(data_br_pixels) < 50:
        raise ValueError("Br verisi için spot piksel sayısı çok az, GMM fit edilemedi.")
    if len(data_bp_pixels) < 50:
        raise ValueError("Bp verisi için spot piksel sayısı çok az, GMM fit edilemedi.")
    if len(data_bt_pixels) < 50:
        raise ValueError("Bt verisi için spot piksel sayısı çok az, GMM fit edilemedi.")

    # --- Gamma hesapla ---
    data_horizontal = np.sqrt(data_bp_pixels**2 + data_bt_pixels**2)
    gamma = np.degrees(np.arctan2(data_horizontal, data_br_pixels))

    # --- GMM Fit (4 bileşen) ---
    gmm_gamma = GaussianMixture(n_components=4, covariance_type='full', random_state=42)
    gmm_gamma.fit(gamma)

    # --- Parametreleri sırala (mean'e göre) ---
    means = gmm_gamma.means_.flatten()
    order = np.argsort(means)
    means = means[order]

    # Artık cut1, cut2, cut3, cut4 GMM bileşenlerinin ortalamaları
    cut1, cut2, cut3, cut4 = means

    return cut1, cut2, cut3, cut4, gmm_gamma

