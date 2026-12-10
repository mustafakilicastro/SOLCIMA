from astropy.io import fits
import os
import pandas as pd
from timer import AnalysisTimer
from config import HEADER_INFO, DATA_Ic_FOLDER, DATA_Br_FOLDER, DATA_Bp_FOLDER, DATA_Bt_FOLDER, HDUL

# ---------------------------
# FITS YÜKLEME FONKSİYONLARI
# ---------------------------

def load_fits_ic(filename_ic, header_info=HEADER_INFO):
    """ IC verisini yükler ve header döner """
    path_ic = os.path.join(DATA_Ic_FOLDER, filename_ic)
    with fits.open(path_ic) as hdul:
        hdu = hdul[HDUL]
        data_ic = hdu.data.astype(float)
        header_ic = hdu.header

    if header_info:
        print(f"========== {filename_ic} (IC) HEADER ==========")
        for key in header_ic.keys():
            value = header_ic[key]
            comment = header_ic.comments[key]
            print(f"{key:20} = {value}    # {comment}")
        print("==========================================")
    return data_ic, header_ic

def load_fits_br(filename_br, header_info=False):
    """ B verisini yükler ve header döner """
    path_br = os.path.join(DATA_Br_FOLDER, filename_br)
    with fits.open(path_br) as hdul:
        hdu = hdul[HDUL]
        data_br = hdu.data.astype(float)
        header_br = hdu.header

    if header_info:
        print(f"========== {filename_br} (B) HEADER ==========")
        for key in header_br.keys():
            value = header_br[key]
            comment = header_br.comments[key]
            print(f"{key:20} = {value}    # {comment}")
        print("==========================================")
    return data_br, header_br

def load_fits_bp(filename_bp, header_info=False):
    """ B verisini yükler ve header döner """
    path_bp = os.path.join(DATA_Bp_FOLDER, filename_bp)
    with fits.open(path_bp) as hdul:
        hdu = hdul[HDUL]
        data_bp = hdu.data.astype(float)
        header_bp = hdu.header

    if header_info:
        print(f"========== {filename_bp} (B) HEADER ==========")
        for key in header_bp.keys():
            value = header_bp[key]
            comment = header_bp.comments[key]
            print(f"{key:20} = {value}    # {comment}")
        print("==========================================")
    return data_bp, header_bp

def load_fits_bt(filename_bt, header_info=False):
    """ B verisini yükler ve header döner """
    path_bt = os.path.join(DATA_Bt_FOLDER, filename_bt)
    with fits.open(path_bt) as hdul:
        hdu = hdul[HDUL]
        data_bt = hdu.data.astype(float)
        header_bt = hdu.header

    if header_info:
        print(f"========== {filename_bt} (B) HEADER ==========")
        for key in header_bt.keys():
            value = header_bt[key]
            comment = header_bt.comments[key]
            print(f"{key:20} = {value}    # {comment}")
        print("==========================================")
    return data_bt, header_bt

# ---------------------------
# TÜM IC VE B DOSYALARINI YÜKLEME
# ---------------------------

def load_fits_all():
    datasets_ic = sorted([f for f in os.listdir(DATA_Ic_FOLDER) if f.endswith(".fits")])
    datasets_br = sorted([f for f in os.listdir(DATA_Br_FOLDER) if f.endswith(".fits")])
    datasets_bp = sorted([f for f in os.listdir(DATA_Bp_FOLDER) if f.endswith(".fits")])
    datasets_bt = sorted([f for f in os.listdir(DATA_Bt_FOLDER) if f.endswith(".fits")])
    print("ANALİZ BAŞLADI.")

    timer = AnalysisTimer()

    print("\n--- IC DOSYALARI ---")
    for filename_ic in datasets_ic:
        print(f"IC Dosyası İşleniyor: {filename_ic}")
        timer.start()
        try:
            load_fits_ic(filename_ic, header_info=HEADER_INFO)
        except Exception as e:
            print(f"IC Yükleme Hatası: {e}")
        elapsed = timer.stop()
        print(f"İşlem süresi: {elapsed:.2f} saniye")

    print("\n--- Br DOSYALARI ---")
    for filename_br in datasets_br:
        print(f"B Dosyası İşleniyor: {filename_br}")
        timer.start()
        try:
            load_fits_br(filename_br, header_info=HEADER_INFO)
        except Exception as e:
            print(f"Br Yükleme Hatası: {e}")
        elapsed = timer.stop()
        print(f"İşlem süresi: {elapsed:.2f} saniye")

    print("\n--- Bp DOSYALARI ---")
    for filename_bp in datasets_bp:
        print(f"Bp Dosyası İşleniyor: {filename_bp}")
        timer.start()
        try:
            load_fits_bp(filename_bp, header_info=HEADER_INFO)
        except Exception as e:
            print(f"Bp Yükleme Hatası: {e}")
        elapsed = timer.stop()
        print(f"İşlem süresi: {elapsed:.2f} saniye")

    print("\n--- Bt DOSYALARI ---")
    for filename_bt in datasets_bt:
        print(f"Bt Dosyası İşleniyor: {filename_bt}")
        timer.start()
        try:
            load_fits_bt(filename_bt, header_info=HEADER_INFO)
        except Exception as e:
            print(f"Bt Yükleme Hatası: {e}")
        elapsed = timer.stop()
        print(f"İşlem süresi: {elapsed:.2f} saniye")

    timer.report()
