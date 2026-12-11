import numpy as np
import pandas as pd
from pathlib import Path

theta_B = 64.5
alpha = np.deg2rad(theta_B + 10)  
beta = np.deg2rad(theta_B - 10)

d = 1000000 / 79

lam_1 = 350
lam_2 = 800 

def m(lam, s, a, b):
    return (1/lam) * s * (np.sin(a) + np.sin(b))

m_1 = m(lam_1, d,alpha,beta)
m_2 = m(lam_2, d,alpha,beta)

#initialize grid
table = {}

table['modes']= np.mgrid[28:65]


#-----------------------------------------------------
#min and max wavelengths
#-----------------------------------------------------

def L_max(m):
    return 22503.11 / (m - 0.5)
def L_min(m):
    return 22503.11 / (m + 0.5)

table['Lambda_max'] = dict(zip(table["modes"], L_max(table['modes'])))
table['Lambda_min'] = dict(zip(table["modes"], L_min(table['modes'])))

#-----------------------------------------------------
#fsr
#-----------------------------------------------------

def fsr(m):
    return 22503.11/(m**2-0.25)

table['FSR'] = dict(zip(table["modes"], fsr(table['modes'])))


#-----------------------------------------------------
#average angular dispersion
#-----------------------------------------------------

def b(m,L,a,d):
    return np.arcsin((m*L/d)-np.sin(a))

def av_ang_D(m):
    l_max = L_max(m)
    l_min = L_min(m)

    b_max = b(m,l_max,alpha,d)
    b_min = b(m,l_min,alpha,d)

    return ((b_max - b_min) / (l_max - l_min))

table['average_angular_dispersion'] = dict(zip(table['modes'], av_ang_D(table['modes'])))


#-----------------------------------------------------
#average linear dispersion
#-----------------------------------------------------

beta_0 = np.deg2rad(54.5)
f = 100

def av_lin_D(m):
    l_max = L_max(m)
    l_min = L_min(m)

    b_max = b(m,l_max,alpha,d)
    b_min = b(m,l_min,alpha,d)

    x_max = f * np.tan(b_max-beta_0)
    x_min = f * np.tan(b_min-beta_0)

    return ((x_max - x_min) / (l_max - l_min))

table['average_linear_dispersion'] = dict(zip(table['modes'], av_lin_D(table['modes'])))


#-----------------------------------------------------
#plate scale measures
#-----------------------------------------------------

table['plate_scale_A_mm'] = dict(zip(table['modes'], 10 / np.array(list(table['average_linear_dispersion'].values()))))

table['plate_scale_pixel'] = dict(zip(table['modes'],0.0054 * np.array(list(table['plate_scale_A_mm'].values()))))


#-----------------------------------------------------
#Resolving power
#-----------------------------------------------------
central_lam = 22503.11 / table['modes']

delta_lam = (2*0.0054) / np.array(list(table['average_linear_dispersion'].values()))
R = central_lam / delta_lam
table["resolving_power"] = dict(zip(table['modes'],R))


#-----------------------------------------------------
#table print
#-----------------------------------------------------

df = pd.DataFrame({
    name: values
    for name, values in table.items()
    if name != "modes"
    })
df = df.reindex(table["modes"]) 
df.index.name = "m"

df = df.rename(columns={
    "Lambda_max": "Lambda max (nm)",
    "Lambda_min": "Lambda min (nm)",
    "FSR": "FSR (nm)",
    "average_angular_dispersion": "Angular dispersion (rad/nm)",
    "average_linear_dispersion" : "Linear dispersion (mm/nm)",
    "plate_scale_A_mm" : "Plate scale (\u00C5/mm)", 
    "plate_scale_pixel" : "Plate scale (pixels)",
    "resolving_power" : "R",
})

df.to_csv(Path(__file__).resolve().parent.parent / "results" / "bifrost_properties.csv")