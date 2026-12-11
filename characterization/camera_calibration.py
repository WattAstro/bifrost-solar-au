import glob
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import median_filter
from pathlib import Path

calib_dir = Path(__file__).resolve().parent.parent / "data" / "camera_calib"
Bias_files = sorted(glob.glob(str(calib_dir / "bias_*.fits")))
Dark_files = sorted(glob.glob(str(calib_dir / "dark_*.fits")))
Flat_files = sorted(glob.glob(str(calib_dir / "realflat_*.fits")))

#no EXPTIME in these headers, set in seconds to get rates
Dark_exptime = 5.0

Gain_header = float(fits.getval(Bias_files[0], "GAIN"))
center = (slice(300, 550), slice(400, 700))



#------------------------------------------------------------------------
#Bias preprocessing
Bias_data = np.array([fits.getdata(fn).astype(float) for fn in Bias_files])
Master_bias = np.mean(Bias_data, axis = 0)

Bias_sigma_frame = np.std(Bias_data, axis=0, ddof=1)
Bias_sigma_master = Bias_sigma_frame / np.sqrt(Bias_data.shape[0])

#read noise from consecutive frame differences
read_noise_pairs = []
for i in range(Bias_data.shape[0] - 1):
    _, _, diff_std = sigma_clipped_stats(Bias_data[i] - Bias_data[i+1], sigma=5)
    read_noise_pairs.append(diff_std / np.sqrt(2))
Read_noise = np.mean(read_noise_pairs)

Bias_levels = np.median(Bias_data, axis=(1,2))

#structure in the master bias
column_profile = np.median(Master_bias, axis=0)
row_profile = np.median(Master_bias, axis=1)
Bias_smooth = median_filter(np.median(Bias_data, axis=0), size=25)
_, _, bias_small_scale_rms = sigma_clipped_stats(np.median(Bias_data, axis=0) - Bias_smooth, sigma=5)

column_patterns = np.array([np.median(frame, axis=0) - np.median(frame) for frame in Bias_data])
column_pattern_jitter = np.std(column_patterns - column_patterns.mean(axis=0), axis=1).mean()

bias_stack_median = np.median(Bias_data, axis=0)
Bias_cosmics = np.sum((Bias_data - bias_stack_median) > 8 * Read_noise, axis=(1,2))



#------------------------------------------------------------------------
#Dark preprocessing
Dark_data = np.array([fits.getdata(fn).astype(float) for fn in Dark_files])

Dark_calib = Dark_data - Master_bias
Master_dark = np.mean(Dark_calib, axis = 0)

Dark_sigma_frame = np.std(Dark_calib, axis = 0, ddof = 1)
Dark_sigma_master = Dark_sigma_frame / np.sqrt(Dark_data.shape[0])

#dark current and amp glow
_, Dark_current, dark_spatial_rms = sigma_clipped_stats(Master_dark, sigma=3)
dark_spatial_rms_expected = Read_noise * np.sqrt(1/Dark_data.shape[0] + 1/Bias_data.shape[0])
Dark_level_systematic = np.std(Bias_levels, ddof=1)
Amp_glow_corner = np.mean(Master_dark[:50,:50])
Amp_glow_corner_100 = np.mean(Master_dark[:100,:100])

_, dark_clip_median, dark_clip_std = sigma_clipped_stats(Master_dark, sigma=3)
Hot_pixels = np.sum(Master_dark > dark_clip_median + 5 * dark_clip_std)

dark_stack_median = np.median(Dark_data, axis=0)
Dark_cosmics = np.sum((Dark_data - dark_stack_median) > 8 * Read_noise, axis=(1,2))



#------------------------------------------------------------------------
#Flats preprocesing
Flat_data = np.array([fits.getdata(fn).astype(float) for fn in Flat_files])

raw_flats = Flat_data
flat_calib = raw_flats - Master_bias - Master_dark[None, :, :]

#gain from photon transfer on consecutive flat pairs
gain_pairs = []
for i in range(Flat_data.shape[0] - 1):
    flat_a = flat_calib[i][center]
    flat_b = flat_calib[i+1][center] * flat_calib[i][center].mean() / flat_calib[i+1][center].mean()
    _, _, flat_diff_std = sigma_clipped_stats(flat_a - flat_b, sigma=5)
    _, _, bias_diff_std = sigma_clipped_stats((Bias_data[i] - Bias_data[i+1])[center], sigma=5)
    signal = 0.5 * (flat_calib[i][center].mean() + flat_calib[i+1][center].mean())
    shot_variance = (flat_diff_std**2 - bias_diff_std**2) / 2
    gain_pairs.append(signal / shot_variance)
Gain = np.mean(gain_pairs)
Gain_sigma = np.std(gain_pairs, ddof=1) / np.sqrt(len(gain_pairs))

#per-frame uncertainty propogation, shot noise in ADU is sqrt(signal/gain)
flat_poisson = np.sqrt(np.clip(flat_calib, 0, None) / Gain)
flat_sigma_each = np.sqrt(flat_poisson**2 + Read_noise**2 + Bias_sigma_master[None,:,:]**2 + Dark_sigma_master[None,:,:]**2)

flat_mean = np.mean(flat_calib, axis=0)
flat_sigma_mean = np.sqrt(np.sum(flat_sigma_each**2,axis=0)) / flat_calib.shape[0]

#normalize
norm = np.mean(flat_mean)
norm_sigma = np.std(flat_mean) / np.sqrt(flat_mean.size)

Master_flat = flat_mean / norm
Flat_sigma_norm = np.abs(Master_flat) * np.sqrt((flat_sigma_mean / np.where(np.abs(flat_mean)<1e-12,1e-12,flat_mean))**2 + (norm_sigma/norm)**2)

#empirical scatter of the 5 flats vs the propagated value
Flat_sigma_empirical = np.std(flat_calib, axis=0, ddof=1) / np.sqrt(flat_calib.shape[0]) / norm

#flat stability, vignetting, prnu
Flat_levels = np.median(flat_calib, axis=(1,2))
flat_ratio = flat_calib[0] / flat_calib[1]
_, _, flat_ratio_rms = sigma_clipped_stats(flat_ratio[100:-100,100:-100], sigma=5)
flat_ratio_expected = np.sqrt(2) * np.sqrt(norm / Gain + Read_noise**2) / norm

Flat_highpass = Master_flat / median_filter(Master_flat, size=25)
_, _, flat_highpass_rms = sigma_clipped_stats(Flat_highpass, sigma=5)
flat_highpass_noise = np.median(Flat_sigma_norm)
PRNU = np.sqrt(max(flat_highpass_rms**2 - flat_highpass_noise**2, 0))
Flat_percentiles = np.percentile(Master_flat, [0.1, 50, 99.9])
Brightest = np.unravel_index(np.argmax(median_filter(Master_flat, size=51)), Master_flat.shape)



#------------------------------------------------------------------------
#error budget of the master frames
budget = {}
budget["read noise / frame (ADU)"] = Read_noise
budget["read noise / frame (e-)"] = Read_noise * Gain
budget["master bias sigma, global RN/sqrt(N) (ADU)"] = Read_noise / np.sqrt(Bias_data.shape[0])
budget["master bias sigma, per-pixel map median (ADU)"] = np.median(Bias_sigma_master)
budget["master dark sigma, global (ADU)"] = Read_noise * np.sqrt(1/Dark_data.shape[0] + 1/Bias_data.shape[0])
budget["master dark sigma, per-pixel map median (ADU)"] = np.median(Dark_sigma_master)
budget["master flat sigma, propagated (median, frac)"] = np.median(Flat_sigma_norm)
budget["master flat sigma, empirical (median, frac)"] = np.median(Flat_sigma_empirical)
budget["flat shot noise / frame (median, frac)"] = np.median(flat_poisson / flat_calib)
budget["flat signal / frame (ADU)"] = norm
budget["flat signal / frame (e-)"] = norm * Gain

print(f"files: {len(Bias_files)} bias, {len(Dark_files)} dark, {len(Flat_files)} flat, shape {Master_bias.shape}")
print()
print(f"gain header        {Gain_header:.3f} e-/ADU")
print(f"gain PTC           {Gain:.4f} +/- {Gain_sigma:.4f} e-/ADU   pairs {np.round(gain_pairs, 4)}")
print()
print(f"bias level         {np.median(Master_bias):.1f} ADU   per-frame medians {Bias_levels}   frame-to-frame std {np.std(Bias_levels, ddof=1):.2f} ADU")
print(f"read noise         {Read_noise:.2f} ADU = {Read_noise*Gain:.2f} e-   pairs {np.round(read_noise_pairs, 2)}")
print(f"bias column ramp   ptp {np.ptp(column_profile):.1f} ADU   edges {column_profile[0]:.1f}, {column_profile[-1]:.1f}   minimum {column_profile.min():.1f}")
print(f"bias row ramp      ptp {np.ptp(row_profile):.1f} ADU")
print(f"bias pattern       column jitter frame-to-frame {column_pattern_jitter:.2f} ADU   small-scale rms {bias_small_scale_rms:.2f} ADU")
print(f"bias cosmics >8RN  per frame {Bias_cosmics}")
print()
print(f"dark current       {Dark_current:.2f} +/- {Dark_level_systematic:.2f} (bias drift) ADU per dark = {Dark_current*Gain:.2f} +/- {Dark_level_systematic*Gain:.2f} e-")
if Dark_exptime is not None:
    print(f"dark current rate  {Dark_current*Gain/Dark_exptime:.4f} +/- {Dark_level_systematic*Gain/Dark_exptime:.4f} e-/s/pix")
print(f"dark spatial rms   {dark_spatial_rms:.2f} ADU   pure read noise would be {dark_spatial_rms_expected:.2f} ADU")
print(f"amp glow           lower-left 50x50 {Amp_glow_corner:.1f} ADU   100x100 {Amp_glow_corner_100:.1f} ADU")
print(f"hot pixels >5sig   {Hot_pixels}")
print(f"dark cosmics >8RN  per frame {Dark_cosmics}")
print()
print(f"flat levels        {Flat_levels}   relative {np.round(Flat_levels/Flat_levels[0], 5)}")
print(f"flat illumination  0.1/50/99.9 pct {np.round(Flat_percentiles, 4)}   brightest (row, col) {Brightest}")
print(f"flat pair ratio    rms {flat_ratio_rms:.5f}   shot+read expected {flat_ratio_expected:.5f}")
print(f"flat highpass rms  {flat_highpass_rms:.5f}   propagated noise {flat_highpass_noise:.5f}   PRNU {PRNU:.5f}")
print()
for name, value in budget.items():
    print(f"{name:50s} {value:.5g}")
