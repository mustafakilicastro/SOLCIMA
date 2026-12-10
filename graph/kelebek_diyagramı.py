import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# DOSYAYI OKU
# ==============================
filename = "butterfly_graph_data/all_spots_sum_new.xlsx"
df = pd.read_excel(filename)

# ==============================
# SÜTUNLAR
# ==============================

x = pd.to_datetime(df.iloc[:,1], errors="coerce")
y = pd.to_numeric(df.iloc[:,5], errors="coerce")
color_value = pd.to_numeric(df.iloc[:,3], errors="coerce")

# NaN temizliği
mask = x.notna() & y.notna() & color_value.notna()
x = x[mask]
y = y[mask]
color_value = color_value[mask]

# ==============================
# GRUPLAR
# ==============================

red_mask   = (color_value >= 0) & (color_value < 100)
blue_mask  = (color_value >= 100) & (color_value < 500)
green_mask = (color_value >= 500)

# ==============================
# GRAFİK
# ==============================

fig, ax = plt.subplots(figsize=(10,6))

# 1️⃣ arkada (küçük)
ax.scatter(x[red_mask], y[red_mask],
           color="red", s=5, label="0–100")

# 2️⃣ orta
ax.scatter(x[blue_mask], y[blue_mask],
           color="blue", s=15, label="100–500")

# 3️⃣ en üst
ax.scatter(x[green_mask], y[green_mask],
           color="green", s=30, label=">500")

# ==============================
# EKSENLER
# ==============================

ax.set_xlabel("Date")
ax.set_ylabel("Value")

ax.grid(True)
ax.legend()

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()