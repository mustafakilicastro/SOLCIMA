# nspot_ic_B_save.py
import os
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.stats import norm
import matplotlib.pyplot as plt
import time
import pwlf



from astropy.time import Time
from astropy.coordinates import get_sun
import astropy.units as u

from config import (
    DATA_Ic_FOLDER, DATA_Br_FOLDER, DATA_Bp_FOLDER, DATA_Bt_FOLDER,
    DATA_SAVE_AREA, MARGIN, MIN_MICROHEM
)



from open_data import load_fits_ic, load_fits_br, load_fits_bp, load_fits_bt

from detection import (
    get_rsun_obs_pix, solar_disk,
    detect_sunspots_basic, filter_small_spots
)

from calculation import spot_area_microhem_sphere, spot_area_error
from roi_threshold import optimum_threshold_roi

from umbra_threshold import (
    compute_umbra_threshold_ic,
    compute_umbra_threshold_gamma_4gmm
)

# --------------------------------------------------
# Meeus P-angle
# --------------------------------------------------
def compute_p_angle(date_obs):
    t = Time(date_obs)
    sun = get_sun(t)

    lam = sun.geocentricmeanecliptic.lon.to(u.rad).value
    eps = np.deg2rad(23.439291)

    return np.arctan2(-np.cos(lam) * np.tan(eps), np.sin(lam))

# --------------------------------------------------
# Stonyhurst grid (merkez referanslı, TAM ÇAP)
# --------------------------------------------------
def draw_stonyhurst_grid(
        ax, h, rsun_pix,
        B0, P_img,
        lon_step=5, lat_step=5):

    x0 = h["CRPIX1"] - 1
    y0 = h["CRPIX2"] - 1
    R = rsun_pix

    lons = np.linspace(-180, 180, 4000)

    for lat_deg in range(-80, 81, lat_step):
        lat = np.deg2rad(lat_deg)

        x_list, y_list = [], []

        for lon_deg in lons:
            lon = np.deg2rad(lon_deg)

            cos_rho = (
                np.sin(lat) * np.sin(B0) +
                np.cos(lat) * np.cos(B0) * np.cos(lon)
            )

            if cos_rho <= 0:
                continue

            rho = np.arccos(cos_rho)
            if rho > np.pi / 2:
                continue

            psi = np.arctan2(
                np.sin(lon),
                np.cos(lon) * np.sin(B0) -
                np.tan(lat) * np.cos(B0)
            )

            r = R * np.sin(rho)

            x_p = r * np.sin(psi)
            y_p = r * np.cos(psi)

            dx = x_p * np.cos(P_img) + y_p * np.sin(P_img)
            dy = -x_p * np.sin(P_img) + y_p * np.cos(P_img)

            x_list.append(x0 + dx)
            y_list.append(y0 - dy)

        ax.plot(
            x_list, y_list,
            color="red",
            lw=1.2 if lat_deg == 0 else 0.6,
            alpha=0.7 if lat_deg == 0 else 0.6
        )

    y = np.linspace(-R, R, 2000)
    x = np.zeros_like(y)

    dx = x * np.cos(P_img) + y * np.sin(P_img)
    dy = -x * np.sin(P_img) + y * np.cos(P_img)

    ax.plot(x0 + dx, y0 - dy, color="cyan", lw=1.2, alpha=0.7)

    lats = np.linspace(-90, 90, 2000)

    for lon_deg in range(-80, 81, lon_step):
        if lon_deg == 0:
            continue

        lon = np.deg2rad(lon_deg)
        lat = np.deg2rad(lats)

        x_p = R * np.cos(lat) * np.sin(lon)
        y_p = -R * np.sin(lat)

        dx = x_p * np.cos(P_img) + y_p * np.sin(P_img)
        dy = -x_p * np.sin(P_img) + y_p * np.cos(P_img)

        ax.plot(x0 + dx, y0 - dy, color="cyan", lw=0.6, alpha=0.6)


if __name__ == "__main__":
    t_global_start = time.perf_counter()

    datasets_ic = sorted(f for f in os.listdir(DATA_Ic_FOLDER) if f.endswith(".fits"))
    datasets_br = sorted(f for f in os.listdir(DATA_Br_FOLDER) if f.endswith(".fits"))
    datasets_bp = sorted(f for f in os.listdir(DATA_Bp_FOLDER) if f.endswith(".fits"))
    datasets_bt = sorted(f for f in os.listdir(DATA_Bt_FOLDER) if f.endswith(".fits"))

    # --------------------------------------------------
    # GÜVENLİK: TÜM DATASETLER EŞİT OLMALI
    # --------------------------------------------------
    if not (len(datasets_ic) == len(datasets_br) ==
            len(datasets_bp) == len(datasets_bt)):
        raise RuntimeError("FITS dosya sayıları eşleşmiyor!")

    # --------------------------------------------------
    # TÜM VERİLER (opsiyonel – ileride global analiz için)
    # --------------------------------------------------
    results_all = []
    file_times = []
    info_rows = []

    for fn_ic, fn_br, fn_bt, fn_bp in zip(
        datasets_ic, datasets_br, datasets_bt, datasets_bp
    ):
        t_file_start = time.perf_counter()

        print(f"\nİşleniyor: {fn_ic}")

        # --------------------------------------------------
        # BU DOSYAYA AİT SONUÇLAR
        # --------------------------------------------------
        results_this_file = []


        try:
            ic, h = load_fits_ic(fn_ic)
            br, _ = load_fits_br(fn_br)
            bp, _ = load_fits_bp(fn_bp)
            bt, _ = load_fits_bt(fn_bt)

            date_obs = h.get("DATE-OBS")
            date_only = date_obs.split("T")[0]

            bh = np.sqrt(bp**2 + bt**2)
            gamma = np.degrees(np.arctan2(bh, br))

            rsun_pix = get_rsun_obs_pix(h)
            ic = solar_disk(ic, rsun_pix, h)
            br = solar_disk(br, rsun_pix, h)

            _, sigma = optimum_threshold_roi(
                ic, h, roi_size=200, spacing=100,
                bin_method="fd", show=False
            )


            confidence = 0.9973
            alpha = 1 - confidence
            tail_prob = alpha
            #tail_prob = alpha / 2
            #z = norm.ppf(1 - tail_prob)

            mean_val = h.get("DATAMEAN", 1.0)
            if not (0.999 < mean_val < 1.001):
                mean_val = 1.0

            z = 2.5

            threshold = mean_val - z * sigma

            spot_mask, labeled, nspots = detect_sunspots_basic(ic, threshold)
            mask, labels, nspots = filter_small_spots(
                spot_mask, labeled, h,
                margin=MARGIN, min_microhem=MIN_MICROHEM
            )

            print(f"threshold: {threshold}, mean_val: {mean_val}, z_value={z}")

            umbra_ic_thr, _ = compute_umbra_threshold_ic(ic, mask, show=False)
            print(f"umbra_threshold: {umbra_ic_thr}")


            cut1, cut2, cut3, cut4, _ = compute_umbra_threshold_gamma_4gmm(
                br, bp, bt, mask
            )

            gamma_threshold = (cut1 + (180 - cut4)) / 2
            gamma_threshold_2 = 180 - gamma_threshold

            # --------------------------------------------------
            # BILGILENDIRME (INFO) SATIRI
            # --------------------------------------------------
            info_rows.append({
                "file_name": fn_ic,
                "date_only": date_only,
                "data_mean": mean_val,
                "threshold": threshold,
                "umbra_ic_threshold": umbra_ic_thr,
                "gamma_threshold": gamma_threshold,
                "gamma_threshold_2": gamma_threshold_2
            })

            x0 = h["CRPIX1"] - 1
            y0 = h["CRPIX2"] - 1

            B0 = np.deg2rad(h["CRLT_OBS"])
            P_img = np.deg2rad(h["CROTA2"])
            L0 = h["CRLN_OBS"]

            R = h["RSUN_OBS"] / abs(h["CDELT1"])

            for s in range(1, nspots + 1):

                m = labels == s
                if not np.any(m):
                    continue

                area = spot_area_microhem_sphere(m, h, MARGIN)
                area_err = spot_area_error(area, h)

                umbra_ic_mask = (ic < umbra_ic_thr) & m
                umbra_gamma_mask = ((gamma < gamma_threshold) | (gamma > gamma_threshold_2)) & m

                if area >= 100.0:
                    umbra_area = spot_area_microhem_sphere(
                        umbra_ic_mask, h, MARGIN
                    )
                    umbra_method = "IC"
                else:
                    umbra_area = spot_area_microhem_sphere(
                        umbra_gamma_mask, h, MARGIN
                    )
                    umbra_method = "GAMMA"

                penumbra = area - umbra_area
                P_U = penumbra / umbra_area if umbra_area > 0 else -1

                y, x = np.where(m)
                dx = np.mean(x) - x0
                dy = y0 - np.mean(y)

                x_p = dx * np.cos(P_img) - dy * np.sin(P_img)
                y_p = dx * np.sin(P_img) + dy * np.cos(P_img)

                r = np.sqrt(x_p**2 + y_p**2) / R
                if r >= 1:
                    continue

                rho = np.arcsin(r)
                psi = np.arctan2(x_p, -y_p)

                lat = np.rad2deg(
                    np.arcsin(
                        np.sin(B0)*np.cos(rho) +
                        np.cos(B0)*np.sin(rho)*np.cos(psi)
                    )
                )

                lon_st = np.rad2deg(
                    np.arctan2(
                        np.sin(rho)*np.sin(psi),
                        np.cos(rho)*np.cos(B0) -
                        np.sin(rho)*np.sin(B0)*np.cos(psi)
                    )
                )

                lon_car = (L0 + lon_st) % 360.0

                print(
                    f"{fn_ic} | Spot {s}: "
                    f"Area={area:.2f} µHem | "
                    f"Umbra={umbra_area:.2f} µHem ({umbra_method}) | "
                    f"P/U={P_U:.2f} | "
                    f"lat={lat:.2f}°, lon={lon_car:.2f}°"
                )

                row = {
                    "filename_ic": fn_ic,
                    "date": date_only,
                    "spot": s,
                    "area_microhem": area,
                    "area_err": area_err,
                    "umbra_area": umbra_area,
                    "umbra_method": umbra_method,
                    "P/U": P_U,
                    "lat_deg": lat,
                    "lon_car_deg": lon_st
                }



                results_this_file.append(row)
                results_all.append(row)

            """
            # --------------------------------------------------
            # Görselleştirme: Stonyhurst grid
            # --------------------------------------------------
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.imshow(ic, cmap="gray", origin="lower")

            draw_stonyhurst_grid(
                ax, h, rsun_pix,
                B0=B0,
                P_img=P_img
            )

            ax.set_title(f"Stonyhurst Grid – {h['DATE-OBS']}")
            ax.set_xlim(ic.shape[1], 0)
            ax.set_ylim(ic.shape[0], 0)
            ax.set_aspect("equal")

            plt.tight_layout()
            plt.show()
            """
            """
            # --------------------------------------------------
            # SEÇİLEN SPOT İÇİN 2x2 ANALİZ GRAFİĞİ
            # --------------------------------------------------

            ANALYZE_SPOT_RANK = 0
            # 0 → en büyük spot
            # 1 → 2. büyük spot
            # 2 → 3. büyük spot

            df_spots = pd.DataFrame(results_this_file)
            df_sorted = df_spots.sort_values(
                "area_microhem", ascending=False
            ).reset_index(drop=True)

            if ANALYZE_SPOT_RANK >= len(df_sorted):
                print(f"⚠️ Seçilen spot yok (rank={ANALYZE_SPOT_RANK})")
            else:
                analyzed_spot = df_sorted.iloc[ANALYZE_SPOT_RANK]
                analyzed_spot_id = int(analyzed_spot["spot"])

                print(
                    f"\n📊 2x2 grafik çiziliyor | "
                    f"Spot rank = {ANALYZE_SPOT_RANK} | "
                    f"Spot ID = {analyzed_spot_id} | "
                    f"Alan = {analyzed_spot['area_microhem']:.2f} µHem"
                )

                # Mask
                spot_mask = labels == analyzed_spot_id

                ic_vals = ic[spot_mask]
                gamma_vals = gamma[spot_mask]

                # ---------------------------------
                # Umbra / Penumbra maskeleri (Ic threshold)
                # ---------------------------------
                umbra_limit = 0.6 * threshold

                umbra_mask_local = ic_vals < umbra_limit
                penumbra_mask_local = (ic_vals >= umbra_limit) & (ic_vals < threshold)

                # Gamma dönüşümü: γ > 90 → 180 − γ
                gamma_mod = gamma_vals.copy()
                gamma_mod[gamma_mod > 90.0] = 180.0 - gamma_mod[gamma_mod > 90.0]

                # -----------------------------
                # 2x2 FIGURE
                # -----------------------------
                fig, axes = plt.subplots(2, 2, figsize=(14, 12))

                # (0,0) Ic Histogram
                axes[0, 0].hist(ic_vals, bins=100, density=True, alpha=0.8)
                axes[0, 0].set_xlabel("Ic (Intensity)")
                axes[0, 0].set_ylabel("Normalized Count")
                axes[0, 0].set_xlim(0, 1)
                axes[0, 0].set_title("Ic Histogram")


                # (0,1) Gamma Histogram
                axes[0, 1].hist(gamma_vals, bins=100, density=True, alpha=0.8)
                axes[0, 1].set_xlabel("γ (deg)")
                axes[0, 1].set_ylabel("Normalized Count")
                axes[0, 1].set_xlim(0, 180)
                axes[0, 1].set_title("Gamma Histogram")

                # (1,0) Spot Görseli (Ic)
                axes[1, 0].imshow(ic, cmap="gray", origin="lower")
                axes[1, 0].contour(
                    spot_mask,
                    levels=[0.5],
                    colors="red",
                    linewidths=1.5
                )
                axes[1, 0].set_title("Seçilen Spot (Ic)")
                axes[1, 0].axis("off")
                axes[1, 0].set_aspect("equal")

                # (1,1) Ic – Gamma Scatter
                axes[1, 1].scatter(gamma_mod, ic_vals, s=5, alpha=0.4)
                axes[1, 1].set_xlabel("γ' (deg)")
                axes[1, 1].set_ylabel("Ic (Intensity)")
                axes[1, 1].set_xlim(0, 90)
                axes[1, 1].set_title("Ic – Gamma İlişkisi")

                fig.suptitle(
                    f"Spot Analizi | Rank {ANALYZE_SPOT_RANK} | "
                    f"Spot ID {analyzed_spot_id}\n{fn_ic}",
                    fontsize=14
                )

                plt.tight_layout(rect=[0, 0, 1, 0.95])
                plt.show()
            """

            # --------------------------------------------------
            # SEÇİLEN SPOT İÇİN 2x2 ANALİZ GRAFİĞİ
            # --------------------------------------------------

            ANALYZE_SPOT_RANK = 0
            # 0 → en büyük spot
            # 1 → 2. büyük spot
            # 2 → 3. büyük spot

            df_spots = pd.DataFrame(results_this_file)
            df_sorted = df_spots.sort_values(
                "area_microhem", ascending=False
            ).reset_index(drop=True)

            if ANALYZE_SPOT_RANK >= len(df_sorted):
                print(f"⚠️ Seçilen spot yok (rank={ANALYZE_SPOT_RANK})")
            else:
                analyzed_spot = df_sorted.iloc[ANALYZE_SPOT_RANK]
                analyzed_spot_id = int(analyzed_spot["spot"])

                print(
                    f"\n📊 2x2 grafik çiziliyor | "
                    f"Spot rank = {ANALYZE_SPOT_RANK} | "
                    f"Spot ID = {analyzed_spot_id} | "
                    f"Alan = {analyzed_spot['area_microhem']:.2f} µHem"
                )

                # -----------------------------
                # Global spot maskesi (2D)
                # -----------------------------
                spot_mask = labels == analyzed_spot_id

                # Ic ve gamma (local)
                ic_vals = ic[spot_mask]
                gamma_vals = gamma[spot_mask]

                # -----------------------------
                # Umbra / Penumbra threshold
                # -----------------------------
                umbra_limit = 0.5 * threshold

                # Local maskeler (1D)
                umbra_mask_local = ic_vals < umbra_limit
                penumbra_mask_local = (ic_vals >= umbra_limit) & (ic_vals < threshold)

                # Global maskeler (2D)
                umbra_mask_global = spot_mask & (ic < umbra_limit)
                penumbra_mask_global = spot_mask & (ic >= umbra_limit) & (ic < threshold)

                # -----------------------------
                # Gamma dönüşümü
                # -----------------------------
                gamma_mod = gamma_vals.copy()
                gamma_mod[gamma_mod > 90.0] = 180.0 - gamma_mod[gamma_mod > 90.0]

                # -----------------------------
                # 2x2 FIGURE
                # -----------------------------
                fig, axes = plt.subplots(2, 2, figsize=(14, 12))

                # ==================================================
                # (0,0) Ic – Br Scatter (Umbra / Penumbra renkli)
                # ==================================================

                # Br local değerleri
                #br_vals = br[spot_mask] ## yön bilgisi mevcut
                br_vals = np.abs(br[spot_mask])

                axes[0, 0].scatter(
                    ic_vals[penumbra_mask_local],
                    br_vals[penumbra_mask_local],
                    s=6,
                    color="blue",
                    alpha=0.5,
                    label="Penumbra"
                )

                axes[0, 0].scatter(
                    ic_vals[umbra_mask_local],
                    br_vals[umbra_mask_local],
                    s=6,
                    color="red",
                    alpha=0.5,
                    label="Umbra"
                )

                axes[0, 0].set_xlabel("Ic (Intensity)")
                axes[0, 0].set_ylabel("Br (Gauss)")
                axes[0, 0].set_title("Ic – Br İlişkisi")
                axes[0, 0].legend()

                # ==================================================
                # (0,1) Ic – |B| Scatter (Umbra / Penumbra renkli)
                # ==================================================

                # Manyetik alan şiddeti |B|
                B_total = np.sqrt(br ** 2 + bp ** 2 + bt ** 2)
                B_total_vals = B_total[spot_mask]

                axes[0, 1].scatter(
                    ic_vals[penumbra_mask_local],
                    B_total_vals[penumbra_mask_local],
                    s=6,
                    color="blue",
                    alpha=0.5,
                    label="Penumbra"
                )

                axes[0, 1].scatter(
                    ic_vals[umbra_mask_local],
                    B_total_vals[umbra_mask_local],
                    s=6,
                    color="red",
                    alpha=0.5,
                    label="Umbra"
                )

                axes[0, 1].set_xlabel("Ic (Intensity)")
                axes[0, 1].set_ylabel("|B| (Gauss)")
                axes[0, 1].set_title("Ic – |B| İlişkisi")
                axes[0, 1].legend()

                # ==================================================
                # (1,0) Spot Görseli (Umbra / Penumbra kontur)
                # ==================================================
                axes[1, 0].imshow(ic, cmap="gray", origin="lower")

                axes[1, 0].contour(
                    penumbra_mask_global,
                    levels=[0.5],
                    colors="blue",
                    linewidths=0.5
                )
                axes[1, 0].contour(
                    umbra_mask_global,
                    levels=[0.5],
                    colors="red",
                    linewidths=0.5
                )

                axes[1, 0].set_title("Umbra / Penumbra (Ic)")
                axes[1, 0].axis("off")
                axes[1, 0].set_aspect("equal")

                # ==================================================
                # (1,1) Ic – Gamma Scatter (renkli)
                # ==================================================
                axes[1, 1].scatter(
                    gamma_mod[penumbra_mask_local],
                    ic_vals[penumbra_mask_local],
                    s=6,
                    alpha=0.5,
                    color="blue",
                    label="Penumbra"
                )
                axes[1, 1].scatter(
                    gamma_mod[umbra_mask_local],
                    ic_vals[umbra_mask_local],
                    s=6,
                    alpha=0.5,
                    color="red",
                    label="Umbra"
                )

                # ==================================================
                # PIECEWISE LINEAR FIT (3 segment, 2 kırılma noktası)
                # ==================================================
                try:
                    # Fit için temiz veri
                    x_fit = gamma_mod
                    y_fit = ic_vals

                    # NaN / inf temizliği
                    valid = np.isfinite(x_fit) & np.isfinite(y_fit)
                    x_fit = x_fit[valid]
                    y_fit = y_fit[valid]

                    # En az veri kontrolü
                    if len(x_fit) > 50:
                        pw_model = pwlf.PiecewiseLinFit(x_fit, y_fit)

                        # 3 segment = 2 breakpoint
                        breaks = pw_model.fit(3)

                        gamma_1 = breaks[1]
                        gamma_2 = breaks[2]

                        # Kırılma noktalarının Ic değerleri
                        ic_gamma_1 = pw_model.predict(gamma_1)
                        ic_gamma_2 = pw_model.predict(gamma_2)

                        # Fit eğrisi
                        x_dense = np.linspace(0, 90, 400)
                        y_dense = pw_model.predict(x_dense)

                        # Fit çizgisi
                        axes[1, 1].plot(
                            x_dense, y_dense,
                            color="black",
                            linewidth=2,
                            label="Piecewise fit"
                        )


                        # Kırılma noktaları
                        axes[1, 1].axvline(
                            gamma_1,
                            color="blue",
                            linestyle="--",
                            linewidth=2,
                            label=f"γ₁ = {gamma_1:.1f}°"
                        )

                        axes[1, 1].axvline(
                            gamma_2,
                            color="green",
                            linestyle="--",
                            linewidth=2,
                            label=f"γ₂ = {gamma_2:.1f}°"
                        )
                        """
                        axes[1, 1].scatter(
                            [gamma_1, gamma_2],
                            [ic_gamma_1[0], ic_gamma_2[0]],
                            color="black",
                            s=80,
                            zorder=10,
                            marker="x",
                            label="Breakpoints"
                        )
                        """

                        print(
                            f"📐 Piecewise breakpoints | "
                            f"γ₁ = {gamma_1:.2f}°, Ic(γ₁) = {ic_gamma_1[0]:.3f} | "
                            f"γ₂ = {gamma_2:.2f}°, Ic(γ₂) = {ic_gamma_2[0]:.3f}"
                        )


                except Exception as e:
                    print("⚠️ Piecewise fit başarısız:", e)

                axes[1, 1].set_xlabel("γ' (deg)")
                axes[1, 1].set_ylabel("Ic (Intensity)")
                axes[1, 1].set_xlim(0, 90)
                axes[1, 1].set_ylim(0, 1)
                axes[1, 1].set_title("Ic – Gamma İlişkisi")
                axes[1, 1].legend()

                # ==================================================
                # Genel başlık
                # ==================================================
                fig.suptitle(
                    f"Spot Analizi | Rank {ANALYZE_SPOT_RANK} | "
                    f"Spot ID {analyzed_spot_id}\n{fn_ic}",
                    fontsize=14
                )

                plt.tight_layout(rect=[0, 0, 1, 0.95])
                plt.show()

            # --------------------------------------------------
            # KAYDETME (EXCEL + TXT)
            # --------------------------------------------------
            base = fn_ic.replace(".fits", "_spots")
            excel_path = os.path.join(DATA_SAVE_AREA, base + ".xlsx")
            txt_path = os.path.join(DATA_SAVE_AREA, base + ".txt")


            df = pd.DataFrame(results_this_file)

            # --------------------------------------------------
            # Spot yoksa güvenli varsayılanlar
            # --------------------------------------------------
            if len(results_this_file) == 0:
                total_spot_area = 0.0
                total_umbra_area = 0.0
                spot_minus_umbra_ratio = np.nan

            # --------------------------------------------------
            # BU DOSYAYA AİT GLOBAL ÖZET
            # --------------------------------------------------
            if len(results_this_file) > 0:

                total_spot_area = df["area_microhem"].sum()
                total_umbra_area = df["umbra_area"].sum()

                try:
                    spot_minus_umbra_ratio = (
                            (total_spot_area - total_umbra_area) / total_umbra_area
                    )
                except ZeroDivisionError:
                    spot_minus_umbra_ratio = np.nan

                print("\n================= DOSYA ÖZETİ =================")
                print(f"Dosya              : {fn_ic}")
                print(f"DATE-OBS           : {date_obs}")
                print(f"Toplam Spot Alanı  : {total_spot_area:.2f} µHem")
                print(f"Toplam Umbra Alanı : {total_umbra_area:.2f} µHem")

                if np.isnan(spot_minus_umbra_ratio):
                    print("(Spot − Umbra) / Umbra Oranı : TANIMSIZ (Umbra = 0)")
                else:
                    print(
                        f"Penumbra / Umbra Oranı : "
                        f"{spot_minus_umbra_ratio:.2f}"
                    )

                print("==============================================\n")

            df.to_excel(excel_path, index=False)

            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(f"# Sunspot analysis for {fn_ic}\n")
                f.write(f"# DATE-OBS: {date_obs}\n\n")

                f.write("=== SPOT LISTESI ===\n")
                f.write(df.to_string(index=False))
                f.write("\n\n")

                f.write("=== GLOBAL OZET ===\n")
                f.write(f"Toplam Spot Alani   : {total_spot_area:.2f} µHem\n")
                f.write(f"Toplam Umbra Alani  : {total_umbra_area:.2f} µHem\n")

                if np.isnan(spot_minus_umbra_ratio):
                    f.write("(Spot − Umbra) / Umbra Orani : TANIMSIZ (Umbra = 0)\n")
                else:
                    f.write(
                        f"Penumbra / Umbra Orani : "
                        f"{spot_minus_umbra_ratio:.2f}\n"
                    )

            print(f"Kayıt tamamlandı:")
            print(f"  → {excel_path}")
            print(f"  → {txt_path}")
            t_file_end = time.perf_counter()
            file_elapsed = t_file_end - t_file_start
            file_times.append(file_elapsed)

            print(f"⏱ Analiz süresi ({fn_ic}): {file_elapsed:.2f} saniye")


        except Exception as e:
            print("Hata:", e)

    t_global_end = time.perf_counter()
    total_elapsed = t_global_end - t_global_start

    print("\n================= ZAMAN ÖZETİ =================")
    print(f"Toplam çalışma süresi : {total_elapsed:.2f} saniye")

    if len(file_times) > 0:
        avg_time = np.mean(file_times)
        print(f"Ortalama dosya süresi : {avg_time:.2f} saniye")
        print(f"Toplam dosya sayısı   : {len(file_times)}")

    print("==============================================")

    # --------------------------------------------------
    # TÜM VERİLERİ TEK BİR EXCEL DOSYASINA YAZ
    # --------------------------------------------------
    if len(results_all) > 0:
        df_all = pd.DataFrame(results_all)

        all_excel_path = os.path.join(
            DATA_SAVE_AREA,
            "ALL_SPOTS_SUMMARY.xlsx"
        )

        df_all.to_excel(all_excel_path, index=False)

        print("\n📊 GLOBAL EXCEL OLUŞTURULDU")
        print(f"  → {all_excel_path}")
    else:
        print("\n⚠ Hiç spot bulunmadığı için global Excel oluşturulmadı.")



    # --------------------------------------------------
    # BILGILENDIRME EXCEL
    # --------------------------------------------------
    if len(info_rows) > 0:
        df_info = pd.DataFrame(info_rows)

        info_excel_path = os.path.join(
            DATA_SAVE_AREA,
            "SPOT_ANALYSIS_INFO.xlsx"
        )

        df_info.to_excel(info_excel_path, index=False)

        print("\nℹ️ BILGILENDIRME EXCEL OLUŞTURULDU")
        print(f"  → {info_excel_path}")
    else:
        print("\n⚠ Bilgilendirme Excel'i için veri yok.")






