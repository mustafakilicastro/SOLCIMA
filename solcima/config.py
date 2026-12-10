#   CONFIG
import os
#   DATA FOLDER
"""
#DATA_Ic_FOLDER = "DATA_Ic_FOLDER"    # Continuum Intensity No Limb Dark !
DATA_Ic_FOLDER = "DATA_Ic_FOLDER/JSOC_2011_2"
DATA_LOS_FOLDER = "DATA_LOS_FOLDER"     # Magnetogram LOS (Line of Sight)
DATA_B_FOLDER = "DATA_B_FOLDER"         # Magnetogram Vector B2ptr transform
"""
#DATA_ALL = "C:/Users/musta/Downloads"
#DATA_ALL = "DATA_Ic_FOLDER"  #Ic_DATA
#DATA_ALL = "C:/Users/musta/Desktop/Solar_Detection_FITS/data_Ic_all/JSOC_2016_2017"

DATA_ALL = "DATA_ALL_3"

DATA_Ic_FOLDER = os.path.join(DATA_ALL, "DATA_Ic_FOLDER")
DATA_Br_FOLDER = os.path.join(DATA_ALL, "DATA_Br_FOLDER")
DATA_Bp_FOLDER = os.path.join(DATA_ALL, "DATA_Bp_FOLDER")
DATA_Bt_FOLDER = os.path.join(DATA_ALL, "DATA_Bt_FOLDER")


SUNSPOTLESS = "Sunspotless/2017_spotless"

HDUL = 1    # SDO_HMI = 1 --- SOHO_MDI = 0


# DATA SAVE
DATA_SAVE_AREA = "DATA_Ic_FOLDER/Ic_DATA_INFO"


#Solar Disc Margin

MARGIN = 10

# Min microhem limit
MIN_MICROHEM = 10

#   HEADER INFO
HEADER_INFO = False         # False - True

#NASA CONFIG
CDELT1               = "CDELT1"    # [arcsec/pixel] image scale in the x direction
CDELT2               = "CDELT2"    # [arcsec/pixel] image scale in the y direction
RSUN_OBS             = "RSUN_OBS"    # [arcsec] angular radius of Sun. Corresponds to
CRPIX1               = "CRPIX1"    # [pixel] CRPIX1: location of the Sun center in C
CRPIX2               = "CRPIX2"    # [pixel] CRPIX2: location of the Sun center in C
DATAMEDN             = "DATAMEDN"    # [I] Median value from all pixels
DATAMEAN             = "DATAMEAN"    # [I] Mean value from all pixels


"""
XTENSION             = "XTENSION"    # binary table extension
BITPIX               = "BITPIX"    # data type of original image
NAXIS                = "NAXIS"    # dimension of original image
NAXIS1               = "NAXIS1"    # length of original image axis
NAXIS2               = "NAXIS2"    # length of original image axis
PCOUNT               = "PCOUNT"    # size of special data area
GCOUNT               = "GCOUNT"    # one data group (required keyword)
BLANK                = "BLANK"    #
DATE                 = "DATE"    # [ISO] HDU creation date
DATE_OBS             = "DATE-OBS"    # [ISO] Observation date {DATE__OBS}
TELESCOP             = "TELESCOP"    # Telescope
INSTRUME             = "INSTRUME"    # For HMI: HMI_SIDE1, HMI_FRONT2, or HMI_COMBINED
WAVELNTH             = "WAVELNTH"    # [angstrom] Wavelength
CAMERA               = "CAMERA"    # Camera
BUNIT                = "BUNIT"    # Physical Units
ORIGIN               = "ORIGIN"    # Origin
CONTENT              = "CONTENT"    # Content
QUALITY              = "QUALITY"    # Level 1.5 quality
BLD_VERS             = "BLD_VERS"    # Code release build number of program that creat
HCAMID               = "HCAMID"    # HMI_SEQ_ID_EXP_PATH
TOTVALS              = "TOTVALS"    # Total values
DATAVALS             = "DATAVALS"    # Data values
MISSVALS             = "MISSVALS"    # Missing values
SATVALS              = "SATVALS"    # Saturated values
NORMALIZ             = "NORMALIZ"    # [DN/s] (MISSING) Original mean value of all on
DATAMIN              = "DATAMIN"  # [I] Minimum value 2
DATAMAX              = "DATAMAX"    # [I] Maximum value from all pixels

DATAMEAN             = "DATAMEAN"    # [I] Mean value from all pixels
DATARMS              = "DATARMS"    # [I] Rms deviation from the mean value of all pi
DATASKEW             = "DATASKEW"    # [I] Skewness from the mean value of all pixels
DATAKURT             = "DATAKURT"    # [I] Kurtosis of all pixels
CTYPE1               = "CTYPE1"    # CTYPE1: HPLN
CTYPE2               = "CTYPE2"    # CTYPE2: HPLT
CRVAL1               = "CRVAL1"    # [arcsec] CRVAL1: x origin
CRVAL2               = "CRVAL2"    # [arcsec] CRVAL2: y origin

CUNIT1               = "CUNIT1"    # [arcsec] CUNIT1: arcsec
CUNIT2               = "CUNIT2"    # [arcsec] CUNIT2: arcsec
CROTA2               = "CROTA2"    # [deg] CROTA2: INST_ROT + SAT_ROT
CRDER1               = "CRDER1"    # [arcsec] CRDER1: estimate of random error in co
CRDER2               = "CRDER2"    # [arcsec] CRDER2: estimate of random error in co
CSYSER1              = "CSYSER1"    # [arcsec] (MISSING) CSYSER1: estimate of systema
CSYSER2              = "CSYSER2"    # [arcsec] (MISSING) CSYSER2: estimate of systema
WCSNAME              = "WCSNAME"    # WCS system name
DSUN_OBS             = "DSUN_OBS"    # [m] Distance from SDO to Sun center.
DSUN_REF             = "DSUN_REF"    # [m] Astronomical Unit
RSUN_REF             = "RSUN_REF"    # [m] Reference radius of the Sun: 696,000,000.0
CRLN_OBS             = "CRLN_OBS"    # [deg] Carrington longitude of the observer
CRLT_OBS             = "CRLT_OBS"    # [deg] Carrington latitude of the observer
HGLN_OBS             = "HGLN_OBS"    # [deg] (MISSING) Stonyhurst longitude from CM of
CAR_ROT              = "CAR_ROT"    # Carrington rotation number of CRLN_OBS
OBS_VR               = "OBS_VR"    # [m/s] velocity of the observer in radial direct
OBS_VW               = "OBS_VW"    # [m/s] velocity of the observer solar
OBS_VN               = "OBS_VN"    # [m/s] velocity of the observer solar
T_OBS                = "T_OBS"    # [TAI] nominal time
T_REC                = "T_REC"    # [TAI] Slot time
TRECEPOC             = "TRECEPOC"    # [TAI] Time of origin {T_REC_epoch}
TRECSTEP             = "TRECSTEP"    # [seconds] ts_eq step {T_REC_step}
TRECUNIT             = "TRECUNIT"    # ts_eq unit {T_REC_unit}
CADENCE              = "CADENCE"    # [seconds] repetition interval
DATASIGN             = "DATASIGN"    # DATASIGN: sign of observable quantity wrt Sun c
HFLID                = "HFLID"    # HMI_SEQ_ID_FRAMELIST
HCFTID               = "HCFTID"    # HMI_SEQ_ID_FOCUS
QLOOK                = "QLOOK"    # QLOOK: 0=final data, 1=quick
CODEVER0             = "CODEVER0" #$Id: HMI_IQUV_averaging.c,v 1.16 2011/02/04 17:19:07 couvidat Exp $    #
CODEVER1             = "CODEVER1" #$Id: interpol_code.c,v 1.1 2010/09/16 20:46:48 couvidat Exp $    # vers
CODEVER2             = "CODEVER2" #$Id: interpol_code.c,v 1.1 2010/09/16 20:46:48 couvidat Exp $    # vers
CODEVER3             = "CODEVER3" #$Id: polcal.c,v 1.4 2010/09/23 20:57:27 schou Exp $    # version of the
CODEVER4             = "CODEVER4" #$Id: hmi_limbdark.c,v 1.9 2012/07/27 23:07:57 phil Exp $    # version o
COEF_VER             = "COEF_VER"    # version of the limb darkening coeficients.
LDCOEF0              = "LDCOEF0"    # limb darkening coeficient 0, center value.
LDCOEF1              = "LDCOEF1"    # limb darkening coeficient 1.
LDCOEF2              = "LDCOEF2"    # limb darkening coeficient 2.
LDCOEF3              = "LDCOEF3"    # limb darkening coeficient 3.
LDCOEF4              = "LDCOEF4"    # limb darkening coeficient 4.
LDCOEF5              = "LDCOEF5"    # limb darkening coeficient 5.
CALVER64             = "CALVER64"    # Calibration Version
RECNUM               = "RECNUM"    # Recnum
DRMS_ID              = "DRMS_ID"    # DRMS ID
PRIMARYK             = "PRIMARYK"    # DRMS primary key
LICENSE              = "LICENSE"    # License attribution
POLICY               = "POLICY"   #
HEADSUM              = "HEADSUM"   # Keyword checksum
LONGSTRN             = "LONGSTRN"    # The HEASARC Long String Convention may be used.
CHECKSUM             = "CHECKSUM"    # HDU checksum updated 2025-09-19T22:10:44
DATASUM              = "DATASUM"    # data unit checksum updated 2025-09-19T22:10:44


"""
