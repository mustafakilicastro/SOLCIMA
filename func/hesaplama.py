import numpy as np

# sabitler
JD_0 = 2398220.0
wc = 14.1844

#girdiler
JD = 2460526.55

# formüller

Dt = JD - JD_0
Lc = 360 - (wc*Dt) % 360

g = (357.529 + 0.98560028 * Dt) % 360

T = (JD - 2451545) / 36525

L0 = (280.46646 + 36000.76983 * T + 0.0003032 * T**2) % 360

Lg = L0 + 1.915*np.sin(np.deg2rad(g)) + 0.200 * np.sin(2*np.deg2rad(g))

L_cm = Lg - Lc

print(L_cm)
print(Lg)
print(Lc)