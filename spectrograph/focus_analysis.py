#----------------------------------------------------
#imports
#----------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import os
from astropy.io import fits
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.interpolate import CubicSpline

#----------------------------------------------------
#files and settings
#----------------------------------------------------

data_dir = os.path.join('data', 'FocusData')
fig_dir = os.path.join('results', 'figures')
os.makedirs(fig_dir, exist_ok=True)

focus_files = {-1.5: 'tickgood.2026-11-03.0015.fits', 1: 'tickone.2026-11-03.0005.fits', 3: 'tickthree.2026-11-03.0009.fits', 4: 'tickfour.2026-11-03.0010.fits', 5: 'tickfive.2026-11-03.0011.fits', 6: 'ticksix.2026-11-03.0012.fits', 7: 'tickseven.2026-11-03.0013.fits', 8: 'tickeight.2026-11-03.0014.fits'}
best_focus = -1.5
repeat_file = 'tickgood.2026-11-03.0016.fits'
blank_files = ['ticktwo.2026-11-03.0006.fits', 'tickgood.2026-11-03.0017.fits']
neon_file = 'EmissionNe.2026-11-03.0018.fits'
nitrogen_file = 'ContinuumN.2026-11-03.0019.fits'

x_columns = [1000, 1500, 2000]
dx = 15
dy = 15
n_orders = 7
fwhm_factor = 2 * np.sqrt(2 * np.log(2))

#----------------------------------------------------
#bifrost design numbers
#----------------------------------------------------

blaze_deg = 64.5
half_angle_deg = 10
gamma_deg = 5
grooves_per_mm = 79
camera_f_mm = 100
pixel_mm = 5.4e-3

#----------------------------------------------------
#basic functions
#----------------------------------------------------

def gaussian(x, amplitude, mean, stddev):
    return amplitude * np.exp(-((x - mean) ** 2) / (2 * stddev ** 2))

def load(name):
    return fits.getdata(os.path.join(data_dir, name)).astype(float)

def pedestal(image):
    return min(np.median(image[:200]), np.median(image[2400:]))

def mean_and_error(values):
    return np.mean(values), np.std(values) / np.sqrt(len(values))

#----------------------------------------------------
#detector functions
#----------------------------------------------------

def measure_read_noise(blank_a, blank_b):
    return np.std((blank_a - blank_b)[200:2300, 200:3100]) / np.sqrt(2)

def measure_gain(frame_a, frame_b):
    box_mean, box_var = [], []
    for y in range(1200, 2400, 4):
        for x in range(400, 3000, 16):
            a, b = frame_a[y:y + 2, x:x + 16], frame_b[y:y + 2, x:x + 16]
            box_mean.append((a.mean() + b.mean()) / 2)
            box_var.append(np.var(a - b * a.sum() / b.sum()) / 2)
    box_mean, box_var = np.array(box_mean), np.array(box_var)
    use = (box_mean > 300) & (box_mean < 5000)
    slope, intercept = np.polyfit(box_mean[use], box_var[use], 1)
    return 1 / slope, use.sum()

#----------------------------------------------------
#order profile functions (adapted from focus_curve.ipynb)
#----------------------------------------------------

def order_profile(image, x):
    profile = np.mean(image[:, x - dx:x + dx], axis=1)
    y_pixels = np.arange(len(profile))
    minima, _ = find_peaks(-profile, distance=20)
    background = CubicSpline(y_pixels[minima], profile[minima])(y_pixels)
    return y_pixels, profile, background

def measure_orders(image, x, ped):
    y_pixels, profile, background = order_profile(image, x)
    orders = profile - background
    maxima, _ = find_peaks(orders, distance=20)
    brightest = np.sort(maxima[np.argsort(orders[maxima])[::-1][:n_orders]])
    results = []
    for i in brightest:
        if i - dy < 0 or i + dy > len(y_pixels):
            continue
        try:
            popt, pcov = curve_fit(gaussian, y_pixels[i - dy:i + dy], orders[i - dy:i + dy], p0=[orders[i], i, 5])
        except RuntimeError:
            continue
        peak_level = profile[i] - ped
        trough_level = background[i] - ped
        peak = peak_level - trough_level
        results.append({'y': popt[1], 'fwhm': fwhm_factor * abs(popt[2]), 'contrast': peak / (peak_level + trough_level), 'peak': peak, 'snr': gain * peak / np.sqrt(gain * peak_level + read_noise_e ** 2)})
    return results

def measure_frame(image):
    ped = pedestal(image)
    results = [r for x in x_columns for r in measure_orders(image, x, ped)]
    results = [r for r in results if np.isfinite(r['fwhm']) and r['fwhm'] < 4 * dy]
    summary = {'n': len(results), 'pedestal': ped, 'y_center': np.median([r['y'] for r in results])}
    for key in ['fwhm', 'contrast', 'peak', 'snr']:
        values = np.array([r[key] for r in results])
        summary[key], summary[key + '_err'] = mean_and_error(values)
        summary[key + '_scatter'] = np.std(values)
    summary['light'] = np.sum([np.sum(np.mean(image[:, x - dx:x + dx], axis=1) - ped) for x in x_columns])
    return summary

#----------------------------------------------------
#gain and read noise from our own frames
#----------------------------------------------------

read_noise_adu = measure_read_noise(load(blank_files[0]), load(blank_files[1]))
best_image, repeat_image = load(focus_files[best_focus]), load(repeat_file)
gain, n_boxes = measure_gain(best_image - pedestal(best_image), repeat_image - pedestal(repeat_image))
read_noise_e = gain * read_noise_adu
print('gain %.3f e-/ADU (PTC, %d boxes)   read noise %.1f ADU = %.1f e-' % (gain, n_boxes, read_noise_adu, read_noise_e))

#----------------------------------------------------
#through-focus measurements
#----------------------------------------------------

positions = sorted(focus_files)
results = {pos: measure_frame(load(focus_files[pos])) for pos in positions}
results['repeat'] = measure_frame(repeat_image)
for key, r in results.items():
    r['scale'] = results[best_focus]['light'] / r['light']
    name = repeat_file if key == 'repeat' else focus_files[key]
    print('%6s  %-32s FWHM %6.2f +/- %4.2f (scatter %4.2f)  contrast %5.3f +/- %5.3f  peak %6.0f +/- %4.0f ADU  scaled %6.0f  light x%5.2f  SNR %5.1f +/- %4.1f  ped %5.0f  n %2d  y %6.0f' % (key, name, r['fwhm'], r['fwhm_err'], r['fwhm_scatter'], r['contrast'], r['contrast_err'], r['peak'], r['peak_err'], r['peak'] * r['scale'], 1 / r['scale'], r['snr'], r['snr_err'], r['pedestal'], r['n'], r['y_center']))
blank = load(blank_files[1])
print('blank frame median %.0f  max-99.9 pct %.0f' % (np.median(blank), np.percentile(blank, 99.9)))

#----------------------------------------------------
#through-focus curve figure
#----------------------------------------------------

peak = np.array([results[p]['peak'] for p in positions])
peak_err = np.array([results[p]['peak_err'] for p in positions])
scale = np.array([results[p]['scale'] for p in positions])
contrast = np.array([results[p]['contrast'] for p in positions])
contrast_err = np.array([results[p]['contrast_err'] for p in positions])

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].errorbar(positions, peak, yerr=peak_err, fmt='o', color='0.6', mfc='none', capsize=3, label='as recorded')
ax[0].errorbar(positions, peak * scale, yerr=peak_err * scale, fmt='o-', color='k', capsize=3, label='scaled to best-focus light level')
ax[0].plot(best_focus, results[best_focus]['peak'], 'o', color='tab:red', ms=10, mfc='none', mew=2, label='best focus')
ax[0].set_yscale('log')
ax[0].set_ylabel('Order peak above background (ADU)')
ax[0].legend(loc='lower left', fontsize=8)
ax[1].errorbar(positions, contrast, yerr=contrast_err, fmt='o-', color='k', capsize=3)
ax[1].plot(best_focus, results[best_focus]['contrast'], 'o', color='tab:red', ms=10, mfc='none', mew=2, label='best focus')
ax[1].set_ylabel('Order contrast (peak - trough)/(peak + trough)')
ax[1].set_ylim(0, 1.05)
ax[1].legend(loc='upper right')
for a in ax:
    a.set_xlabel('Camera focus lens position (ticks)')
    a.set_xticks([-1.5, 0, 1, 2, 3, 4, 5, 6, 7, 8], ['-1.5', '0', '1', '2', '3', '4', '5', '6', '7', '8'])
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'through_focus_curve.png'), dpi=200)
plt.close()

#----------------------------------------------------
#focus comparison figure
#----------------------------------------------------

fig, ax = plt.subplots(2, 4, figsize=(14, 6.5), gridspec_kw={'height_ratios': [1.3, 1]})
for j, pos in enumerate([-1.5, 1, 3, 8]):
    image = load(focus_files[pos])
    yc = int(results[pos]['y_center'])
    cut = image[yc - 150:yc + 150, 1350:1650]
    lo, hi = np.percentile(cut, [1, 99.5])
    ax[0, j].imshow(cut, origin='lower', cmap='gray', vmin=lo, vmax=hi, extent=[1350, 1650, yc - 150, yc + 150])
    ax[0, j].set_title('%g ticks' % pos)
    ax[0, j].set_xlabel('x (pixels)')
    y_pixels, profile, background = order_profile(image, 1500)
    window = slice(yc - 150, yc + 150)
    level = profile[window] - pedestal(image)
    ax[1, j].plot(y_pixels[window] - yc, level / level.max(), 'k', lw=1)
    ax[1, j].set_xlabel('y - y$_c$ (pixels)')
    ax[1, j].set_ylim(0, 1.05)
ax[0, 0].set_ylabel('y (pixels)')
ax[1, 0].set_ylabel('Normalized counts at x = 1500')
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'focus_comparison.png'), dpi=200)
plt.close()

#----------------------------------------------------
#neon line widths at best focus
#----------------------------------------------------

neon = load(neon_file)
neon_sub = neon - np.median(neon)
search = neon_sub.copy()
pixels = np.arange(-25, 26)
fwhm_x, fwhm_y = [], []
for k in range(80):
    iy, ix = np.unravel_index(np.argmax(search), search.shape)
    search[max(iy - 25, 0):iy + 25, max(ix - 25, 0):ix + 25] = 0
    if neon[iy, ix] > 60000 or neon_sub[iy, ix] < 1500 or not (30 <= ix <= 3320 and 30 <= iy <= 2500):
        continue
    box = neon_sub[iy - 25:iy + 26, ix - 25:ix + 26]
    x_profile = box[20:31, :].sum(axis=0)
    y_profile = box[:, 20:31].sum(axis=1)
    try:
        px, _ = curve_fit(gaussian, pixels, x_profile, p0=[x_profile.max(), 0, 3])
        py, _ = curve_fit(gaussian, pixels, y_profile, p0=[y_profile.max(), 0, 3])
    except RuntimeError:
        continue
    fwhm_x.append(fwhm_factor * abs(px[2]))
    fwhm_y.append(fwhm_factor * abs(py[2]))
fwhm_x, fwhm_y = np.array(fwhm_x), np.array(fwhm_y)
print('neon spots %d  FWHM x (dispersion) median %.2f  16-84 %s   FWHM y median %.2f  16-84 %s' % (len(fwhm_x), np.median(fwhm_x), np.round(np.percentile(fwhm_x, [16, 84]), 2), np.median(fwhm_y), np.round(np.percentile(fwhm_y, [16, 84]), 2)))

#----------------------------------------------------
#design dispersion at na d
#----------------------------------------------------

alpha = np.radians(blaze_deg + half_angle_deg)
beta = np.radians(blaze_deg - half_angle_deg)
gamma = np.radians(gamma_deg)
groove_nm = 1e6 / grooves_per_mm
lambda_na = 589.3
order_na = groove_nm * np.cos(gamma) * (np.sin(alpha) + np.sin(beta)) / lambda_na
m = round(order_na)
beta_na = np.arcsin(m * lambda_na / (groove_nm * np.cos(gamma)) - np.sin(alpha))
mm_per_nm = camera_f_mm * m / (groove_nm * np.cos(gamma) * np.cos(beta_na))
design_nm_per_pixel = pixel_mm / mm_per_nm
print('design (gamma = %g deg): na d order %.2f -> m = %d   FSR %.1f nm   %.4f nm/pixel   D2-D1 = %.0f pixels' % (gamma_deg, order_na, m, lambda_na / m, design_nm_per_pixel, (589.592 - 588.995) / design_nm_per_pixel))
print('line FWHM %.3f nm   R = %.0f   2 km/s shift = %.2f pixels' % (np.median(fwhm_x) * design_nm_per_pixel, lambda_na / (np.median(fwhm_x) * design_nm_per_pixel), lambda_na * 2 / 3e5 / design_nm_per_pixel))

#----------------------------------------------------
#calibration image figures
#----------------------------------------------------

def stretch(image):
    lo, hi = np.percentile(image, [5, 99.8])
    return np.arcsinh(np.clip((image - lo) / (hi - lo), 0, None) * 10)

panels = [(focus_files[best_focus], 'White light continuum (-1.5 ticks)'), (neon_file, 'Neon emission lamp'), (nitrogen_file, 'Nitrogen lamp')]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for a, (name, title) in zip(ax, panels):
    a.imshow(stretch(load(name)), origin='lower', cmap='gray', vmin=0, vmax=np.arcsinh(10))
    a.set_title(title)
    a.set_xlabel('x (pixels, dispersion)')
ax[0].set_ylabel('y (pixels, cross-dispersion)')
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'calibration_frames.png'), dpi=200)
plt.close()

nitrogen = load(nitrogen_file)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
ax[0].imshow(np.arcsinh(np.clip(neon_sub[1700:2150, 1200:1900], 0, None) / 300), origin='lower', cmap='gray', extent=[1200, 1900, 1700, 2150])
ax[0].set_title('Neon lamp (zoom)')
ax[0].set_xlabel('x (pixels)')
ax[0].set_ylabel('y (pixels)')
ax[1].imshow(np.arcsinh(np.clip(nitrogen[1800:2250, 700:1400] - np.median(nitrogen), 0, None) / 100), origin='lower', cmap='gray', extent=[700, 1400, 1800, 2250])
ax[1].set_title('Nitrogen lamp (zoom)')
ax[1].set_xlabel('x (pixels)')
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'calibration_zooms.png'), dpi=200)
plt.close()
