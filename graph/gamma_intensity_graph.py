import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# DOSYAYI OKU
# ==============================
filename = "H_grubu_lekeler_gamma_intensity_new2.txt"

df = pd.read_csv(
    filename,
    sep=r"\s+",
    header=None,
    comment="#",
    engine="python",
    on_bad_lines="skip"
)

# ==============================
# SÜTUNLAR (numeric'e zorla)
# ==============================
x_blue = pd.to_numeric(df.iloc[:, 3], errors="coerce")
y_blue = pd.to_numeric(df.iloc[:, 5], errors="coerce")

x_red  = pd.to_numeric(df.iloc[:, 4], errors="coerce")
y_red  = pd.to_numeric(df.iloc[:, 6], errors="coerce")

area = pd.to_numeric(df.iloc[:, 7], errors="coerce")

# NaN temizliği
mask_blue = x_blue.notna() & y_blue.notna()
mask_red  = x_red.notna() & y_red.notna()

mask_area = area.notna() & y_blue.notna()

area = area[mask_area]

x_blue = x_blue[mask_blue]
y_blue = y_blue[mask_blue]

x_red  = x_red[mask_red]
y_red  = y_red[mask_red]

# ==============================
# İSTATİSTİKLER
# ==============================
mean_x_blue = x_blue.mean()
mean_y_blue = y_blue.mean()
std_x_blue  = x_blue.std()
std_y_blue  = y_blue.std()

mean_x_red  = x_red.mean()
mean_y_red  = y_red.mean()
std_x_red   = x_red.std()
std_y_red   = y_red.std()

print("MAVİ:")
print(f"⟨x⟩ = {mean_x_blue:.3f}, ⟨y⟩ = {mean_y_blue:.3f}, σx = {std_x_blue:.3f}, σy = {std_y_blue:.3f}")

print("KIRMIZI:")
print(f"⟨x⟩ = {mean_x_red:.3f}, ⟨y⟩ = {mean_y_red:.3f}, σx = {std_x_red:.3f}, σy = {std_y_red:.3f}")

# ==============================
# GRAFİK
# ==============================
fig, ax = plt.subplots(figsize=(8, 6))

ax.scatter(x_blue, y_blue, color="blue", s=25, label="Mavi noktalar")
ax.scatter(x_red,  y_red,  color="red",  s=25, label="Kırmızı noktalar")

# Ortalama noktaları
ax.scatter(mean_x_blue, mean_y_blue, color="blue", s=120, marker="X")
ax.scatter(mean_x_red,  mean_y_red,  color="red",  s=120, marker="X")

# ==============================
# Ortalama ± std (Y yönü)
# ==============================
ax.axhline(mean_y_blue, color="blue", linestyle="--", alpha=0.6)
ax.axhline(mean_y_blue + 3*std_y_blue, color="blue", linestyle=":", alpha=0.5)
ax.axhline(mean_y_blue - 3*std_y_blue, color="blue", linestyle=":", alpha=0.5)

ax.axhline(mean_y_red, color="red", linestyle="--", alpha=0.6)
ax.axhline(mean_y_red + 3*std_y_red, color="red", linestyle=":", alpha=0.5)
ax.axhline(mean_y_red - 3*std_y_red, color="red", linestyle=":", alpha=0.5)

# ==============================
# Ortalama ± std (X yönü)  ← EKLENEN KISIM
# ==============================
ax.axvline(mean_x_blue, color="blue", linestyle="--", alpha=0.6)
ax.axvline(mean_x_blue + 3*std_x_blue, color="blue", linestyle=":", alpha=0.5)
ax.axvline(mean_x_blue - 3*std_x_blue, color="blue", linestyle=":", alpha=0.5)

ax.axvline(mean_x_red, color="red", linestyle="--", alpha=0.6)
ax.axvline(mean_x_red + 3*std_x_red, color="red", linestyle=":", alpha=0.5)
ax.axvline(mean_x_red - 3*std_x_red, color="red", linestyle=":", alpha=0.5)

# ==============================
# ORTALAMA NOKTALARINDAN GEÇEN DOĞRU
# ==============================
x_line = np.array([mean_x_blue, mean_x_red])
y_line = np.array([mean_y_blue, mean_y_red])

ax.plot(x_line, y_line, color="black", linewidth=2,
        label="⟨x⟩–⟨y⟩ doğrusu")

# ==============================
# SİYAH DOĞRU İÇİN ±3σ BANDI
# (y yönünde, pooled std)
# ==============================

# Birleşik (pooled) y-standart sapması
std_y_pooled = np.sqrt(0.5 * (std_y_blue**2 + std_y_red**2))

# ±3σ sınırları
y_line_plus_3s  = y_line + 3 * std_y_pooled
y_line_minus_3s = y_line - 3 * std_y_pooled

ax.plot(x_line, y_line_plus_3s,
        color="black", linestyle=":", linewidth=1.5,
        label="+3σ bandı")

ax.plot(x_line, y_line_minus_3s,
        color="black", linestyle=":", linewidth=1.5,
        label="-3σ bandı")


# ==============================
# EKSENLER
# ==============================
ax.set_xlim(0, 90)
ax.set_ylim(0, 1)

ax.set_xlabel("Gamma (γ) angle")
ax.set_ylabel("Intensity (norm)")
ax.legend()
ax.grid(True)

plt.show()


import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ==============================
# VERİ TEMİZLEME
# ==============================

area = np.array(area)
y_blue = np.array(y_red)

mask = (
    (area > 0) &                # log ve power için gerekli
    np.isfinite(area) &
    np.isfinite(y_blue)
)

xdata = area[mask]
ydata = y_blue[mask]

print(f"Kullanılan veri sayısı: {len(xdata)}")

# ==============================
# MODEL TANIMLARI
# ==============================

# 1) LOG MODEL
def log_model(x, a, b):
    return a * np.log(x) + b

# 2) EXPONENTIAL MODEL
def exp_model(x, A, x0, C):
    return A * np.exp(-x / x0) + C

# 3) POWER LAW MODEL
def power_model(x, A, k, C):
    return A * (x ** k) + C

# 4) SATURATION MODEL
def sat_model(x, A, B, C):
    return A / (x + B) + C

# ==============================
# FIT + R² HESAP FONKSİYONU
# ==============================

def fit_and_r2(model, x, y, p0):
    popt, _ = curve_fit(model, x, y, p0=p0, maxfev=10000)
    y_pred = model(x, *popt)

    ss_res = np.sum((y - y_pred)**2)
    ss_tot = np.sum((y - np.mean(y))**2)

    r2 = 1 - ss_res / ss_tot
    return popt, r2

# ==============================
# FITLER
# ==============================

# LOG
popt_log, r2_log = fit_and_r2(log_model, xdata, ydata, [-0.1, 0.5])

# EXP
popt_exp, r2_exp = fit_and_r2(exp_model, xdata, ydata, [0.5, 100, 0.2])

# POWER
popt_pow, r2_pow = fit_and_r2(power_model, xdata, ydata, [0.5, -0.3, 0.2])

# SATURATION
popt_sat, r2_sat = fit_and_r2(sat_model, xdata, ydata, [10, 10, 0.2])

# ==============================
# SONUÇLARI YAZDIR
# ==============================

print("\n--- MODEL SONUÇLARI ---")
print(f"LOG       R² = {r2_log:.4f}")
print(f"EXP       R² = {r2_exp:.4f}")
print(f"POWER     R² = {r2_pow:.4f}")
print(f"SAT       R² = {r2_sat:.4f}")

# ==============================
# GRAFİK
# ==============================

x_fit = np.linspace(min(xdata), max(xdata), 500)

fig, ax = plt.subplots(figsize=(8, 6))

# Veri
ax.scatter(xdata, ydata, s=20, label="Veri")

# Modeller
ax.plot(x_fit, log_model(x_fit, *popt_log),
        label=f"Log (R²={r2_log:.2f})")

ax.plot(x_fit, exp_model(x_fit, *popt_exp),
        label=f"Exp (R²={r2_exp:.2f})")

ax.plot(x_fit, power_model(x_fit, *popt_pow),
        label=f"Power (R²={r2_pow:.2f})")

ax.plot(x_fit, sat_model(x_fit, *popt_sat),
        label=f"Sat (R²={r2_sat:.2f})")

# Eksenler
#ax.set_xlim(5, 800)
#ax.set_ylim(0.1, 0.6)

ax.set_xlabel("Area (microhem)")
ax.set_ylabel("Intensity (norm)")

ax.legend()
ax.grid(True)

plt.show()