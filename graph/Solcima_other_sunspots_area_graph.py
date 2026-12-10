import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# DOSYALARI OKU
# ==============================

filename_solcima = "Solcima_other_sunspots_area/TOTAL_SUNSPOT_AREA.xlsx"
filename_debrecen = "Solcima_other_sunspots_area/Debrecen_Database_1996-2018.xlsx"
filename_greenwich = "Solcima_other_sunspots_area/Greenwich_Database_1996-2016.xlsx"
filename_mandal = "Solcima_other_sunspots_area/Mandal_Database_1996-2023.xlsx"
filename_mitaka = "Solcima_other_sunspots_area/Mitaka_Database_1998-2024.xlsx"

df_solcima = pd.read_excel(filename_solcima)
df_debrecen = pd.read_excel(filename_debrecen)
df_greenwich = pd.read_excel(filename_greenwich)
df_mandal = pd.read_excel(filename_mandal)
df_mitaka = pd.read_excel(filename_mitaka)


# ==============================
# SOLCIMA
# ==============================

solcima = pd.DataFrame({
    "date": pd.to_datetime(df_solcima.iloc[:,1], errors="coerce").dt.normalize(),
    "area": pd.to_numeric(df_solcima.iloc[:,2], errors="coerce")
}).dropna()

solcima = solcima[solcima["area"] != 0]


# ==============================
# DEBRECEN
# ==============================

debrecen_date = pd.to_datetime(dict(
    year=df_debrecen.iloc[:,1],
    month=df_debrecen.iloc[:,2],
    day=df_debrecen.iloc[:,3]
), errors="coerce")

debrecen = pd.DataFrame({
    "date": debrecen_date,
    "area": pd.to_numeric(df_debrecen.iloc[:,11], errors="coerce")
}).dropna()

debrecen = debrecen[debrecen["area"] != 0]


# ==============================
# GREENWICH
# ==============================

greenwich_date = pd.to_datetime(dict(
    year=df_greenwich.iloc[:,0],
    month=df_greenwich.iloc[:,1],
    day=df_greenwich.iloc[:,2]
), errors="coerce")

greenwich = pd.DataFrame({
    "date": greenwich_date,
    "area": pd.to_numeric(df_greenwich.iloc[:,3], errors="coerce")
}).dropna()

greenwich = greenwich[greenwich["area"] != 0]


# ==============================
# MANDAL
# ==============================

mandal_date = pd.to_datetime(dict(
    year=df_mandal.iloc[:,0],
    month=df_mandal.iloc[:,1],
    day=df_mandal.iloc[:,2]
), errors="coerce")

mandal = pd.DataFrame({
    "date": mandal_date,
    "area": pd.to_numeric(df_mandal.iloc[:,5], errors="coerce")
}).dropna()

mandal = mandal[mandal["area"] != 0]


# ==============================
# MITAKA
# ==============================

mitaka_date = pd.to_datetime(
    df_mitaka.iloc[:,0].astype(str),
    format="%Y%m%d",
    errors="coerce"
)

mitaka = pd.DataFrame({
    "date": mitaka_date,
    "area": pd.to_numeric(df_mitaka.iloc[:,3], errors="coerce")
}).dropna()

mitaka = mitaka[mitaka["area"] != 0]


# ==============================
# TARİH EŞLEŞTİRME
# ==============================

pair_debrecen = pd.merge(solcima, debrecen, on="date", suffixes=("_solcima","_debrecen"))
pair_greenwich = pd.merge(solcima, greenwich, on="date", suffixes=("_solcima","_greenwich"))
pair_mandal = pd.merge(solcima, mandal, on="date", suffixes=("_solcima","_mandal"))
pair_mitaka = pd.merge(solcima, mitaka, on="date", suffixes=("_solcima","_mitaka"))


# ==============================
# LINEAR FIT FONKSİYONU
# ==============================

def linear_fit(x, y):

    slope, intercept = np.polyfit(x, y, 1)
    y_fit = slope*x + intercept

    ss_res = np.sum((y - y_fit)**2)
    ss_tot = np.sum((y - np.mean(y))**2)

    r2 = 1 - ss_res/ss_tot

    return slope, intercept, r2


# ==============================
# GRAFİK
# ==============================

fig, axs = plt.subplots(2,2, figsize=(12,10))


datasets = [
    (pair_debrecen["area_debrecen"], pair_debrecen["area_solcima"], "Debrecen", axs[0,0]),
    (pair_greenwich["area_greenwich"], pair_greenwich["area_solcima"], "Greenwich", axs[0,1]),
    (pair_mandal["area_mandal"], pair_mandal["area_solcima"], "Mandal", axs[1,0]),
    (pair_mitaka["area_mitaka"], pair_mitaka["area_solcima"], "Mitaka", axs[1,1]),
]


for x, y, name, ax in datasets:

    slope, intercept, r2 = linear_fit(x.values, y.values)

    print(f"{name}")
    print(f"Slope = {slope:.4f}")
    print(f"R² = {r2:.4f}")
    print("---------------")

    ax.scatter(x, y, s=8, color="black")

    x_line = np.linspace(min(x), max(x), 100)
    y_line = slope*x_line + intercept

    ax.plot(x_line, y_line, color="red", linestyle="--")

    xy_min = min(x_line.min(), y_line.min())
    xy_max = max(x_line.max(), y_line.max())
    ax.plot([xy_min, xy_max], [xy_min, xy_max], color="blue", linestyle="--", linewidth=0.5)

    ax.set_title(f"SOLCIMA vs {name}")
    ax.set_xlabel(f"{name} Area")
    ax.set_ylabel("SOLCIMA Area")

    ax.text(0.05,0.85,
            f"slope = {slope:.3f}\nintercept = {intercept:.3f}\nR² = {r2:.3f}",
            transform=ax.transAxes)


plt.tight_layout()
plt.show()
