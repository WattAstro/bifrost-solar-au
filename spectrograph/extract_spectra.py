#----------------------------------------------------
#imports
#----------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import os
from astropy.io import fits
from scipy.signal import find_peaks

#----------------------------------------------------
#files and settings
#----------------------------------------------------

data_dir = os.path.join('data', 'FocusData')
fig_dir = os.path.join('results', 'figures')
os.makedirs(fig_dir, exist_ok=True)

white_file = 'tickgood.2026-11-03.0015.fits'
neon_file = 'EmissionNe.2026-11-03.0018.fits'
nitrogen_file = 'ContinuumN.2026-11-03.0019.fits'
blank_files = ['ticktwo.2026-11-03.0006.fits', 'tickgood.2026-11-03.0017.fits']

start_x = 1500
step = 10
search = 5
min_height = 80
half_width = 10
saturation = 60000
bright_prominence = 300
faint_prominence = 60
min_lines = 15
match_tolerances = [8, 4, 4, 4]
faint_tolerance = 4
na_d = np.array([588.995, 589.592])

#----------------------------------------------------
#ne i lines (nm, air; checked against the nist asd, 511-569 nm lines are faint and only used in the final fit)
#----------------------------------------------------

neon_lines = np.array([511.6503, 533.0778, 534.1094, 534.3283, 540.0562, 568.9816, 576.4419, 582.0156, 585.2488, 588.1895, 594.4834, 597.5534, 602.9997, 607.4338, 609.6163, 612.8450, 614.3063, 616.3594, 621.7281, 626.6495, 630.4789, 633.4428, 638.2991, 640.2248, 650.6528, 653.2882, 659.8953, 667.8276, 671.7043, 692.9467, 703.2413, 717.3938, 724.5167])

#----------------------------------------------------
#hand identifications in the order at y = 1889 (x = 1500)
#----------------------------------------------------

seed_y = 1889
seed_guess_x = np.array([320, 778, 1007, 1352, 1512, 1742, 2365, 2988])
seed_lam = np.array([602.9997, 607.4338, 609.6163, 612.8450, 614.3063, 616.3594, 621.7281, 626.6495])

#----------------------------------------------------
#image functions
#----------------------------------------------------

def load(name):
    return fits.getdata(os.path.join(data_dir, name)).astype(float)

def pedestal(image):
    top_level = np.median(image[:200])
    bottom_level = np.median(image[2400:])
    return min(top_level, bottom_level)

def column_profile(image, x, width):
    columns = image[:, x - width // 2:x + width // 2]
    return np.mean(columns, axis=1)

#----------------------------------------------------
#tracing functions
#----------------------------------------------------

def find_order_center(profile, y_guess):
    search_window = profile[y_guess - search:y_guess + search + 1]
    y_peak = y_guess - search + np.argmax(search_window)
    height = profile[y_peak] - np.min(profile[y_peak - 14:y_peak + 15])
    core = profile[y_peak - 4:y_peak + 5]
    core = core - np.min(core)
    centroid = y_peak - 4 + np.sum(np.arange(9) * core) / np.sum(core)
    return centroid, height

def walk_along_order(image, y_start, direction):
    xs = []
    ys = []
    y_now = float(y_start)
    slope = 0.0
    if direction == 1:
        x = start_x
    else:
        x = start_x - step
    while step <= x <= image.shape[1] - step:
        y_guess = int(round(y_now + slope * step * direction))
        if y_guess < 20 or y_guess > image.shape[0] - 20:
            break
        profile = column_profile(image, x, step)
        y_new, height = find_order_center(profile, y_guess)
        if height < min_height:
            break
        if len(xs) > 0:
            new_slope = (y_new - y_now) / (step * direction)
            slope = 0.7 * slope + 0.3 * new_slope
        xs.append(x)
        ys.append(y_new)
        y_now = y_new
        x += step * direction
    return xs, ys

def fit_trace(xs, ys):
    keep = np.ones(len(xs), bool)
    for iteration in range(5):
        coeffs = np.polyfit(xs[keep], ys[keep], 3)
        resid = ys - np.polyval(coeffs, xs)
        clip_limit = max(3 * 1.4826 * np.median(np.abs(resid[keep])), 0.5)
        keep = np.abs(resid) < clip_limit
    trace = {}
    trace['coeffs'] = coeffs
    trace['x_lo'] = xs[keep].min()
    trace['x_hi'] = xs[keep].max()
    trace['rms'] = np.std(resid[keep])
    return trace

def trace_order(image, y_start):
    right_x, right_y = walk_along_order(image, y_start, 1)
    left_x, left_y = walk_along_order(image, y_start, -1)
    xs = np.array(left_x[::-1] + right_x)
    ys = np.array(left_y[::-1] + right_y)
    return fit_trace(xs, ys)

def extract(image, coeffs):
    spectrum = np.full(image.shape[1], np.nan)
    for x in range(image.shape[1]):
        y = int(round(np.polyval(coeffs, x)))
        if half_width <= y < image.shape[0] - half_width:
            aperture = image[y - half_width:y + half_width + 1, x]
            spectrum[x] = np.mean(aperture)
    return spectrum

#----------------------------------------------------
#line finding function
#----------------------------------------------------

def find_lines(spectrum, raw, coeffs, prominence):
    peaks, _ = find_peaks(np.nan_to_num(spectrum), prominence=prominence, distance=15)
    away_from_ends = (peaks >= 15) & (peaks < len(spectrum) - 15)
    centers = []
    for peak in peaks[away_from_ends]:
        y = int(round(np.polyval(coeffs, peak)))
        raw_cutout = raw[y - half_width:y + half_width + 1, peak - 10:peak + 11]
        if raw_cutout.max() > saturation:
            continue
        window = spectrum[peak - 10:peak + 11] - np.nanmin(spectrum[peak - 10:peak + 11])
        centroid = peak - 10 + np.sum(np.arange(21) * window) / np.sum(window)
        centers.append(centroid)
    return np.array(centers)

#----------------------------------------------------
#wavelength solution functions, m * lambda = P3(x) + m * P1(x)
#----------------------------------------------------

def solution_terms(x, m, full):
    x, m = np.broadcast_arrays(np.asarray(x, float), np.asarray(m, float))
    x_scaled = (x - 1650) / 1650
    m_scaled = (m - 34) / 4
    terms = [np.ones_like(x_scaled), x_scaled, x_scaled ** 2, x_scaled ** 3]
    if full:
        terms += [m_scaled, x_scaled * m_scaled]
    return np.array(terms).T

def fit_solution(x, m, lam, full):
    m_lambda = np.asarray(m) * np.asarray(lam)
    coeffs = np.linalg.lstsq(solution_terms(x, m, full), m_lambda, rcond=None)[0]
    return coeffs

def wavelength_at(x, m, coeffs, full):
    m_lambda = solution_terms(x, m, full) @ coeffs
    return m_lambda / np.asarray(m, float)

def nm_per_pixel(x, m, coeffs, full):
    x = np.asarray(x)
    return wavelength_at(x + 0.5, m, coeffs, full) - wavelength_at(x - 0.5, m, coeffs, full)

#----------------------------------------------------
#line matching function (start from the seed order, then refit with every match)
#----------------------------------------------------

def match_lines(order_m, centers, seed_m, seed_x, full):
    coeffs = fit_solution(seed_x, np.full(len(seed_x), seed_m), seed_lam, False)
    coeffs_are_full = False
    for tolerance in match_tolerances:
        matched = []
        for m, line_x in zip(order_m, centers):
            for x in line_x:
                lam = wavelength_at(x, m, coeffs, coeffs_are_full)
                nearest = neon_lines[np.argmin(np.abs(neon_lines - lam))]
                offset_px = abs(nearest - lam) / nm_per_pixel(x, m, coeffs, coeffs_are_full)
                if offset_px < tolerance:
                    matched.append((m, x, nearest))
        matched = np.array(matched)
        if len(matched) < 6:
            return matched, None, None
        coeffs = fit_solution(matched[:, 1], matched[:, 0], matched[:, 2], full)
        coeffs_are_full = full
    resid = matched[:, 2] - wavelength_at(matched[:, 1], matched[:, 0], coeffs, full)
    return matched, coeffs, resid

#----------------------------------------------------
#trace every order in the white light frame
#----------------------------------------------------

bias = np.mean([load(name) for name in blank_files], axis=0)
white_raw = load(white_file)
white = white_raw - bias
white -= pedestal(white)
order_y, _ = find_peaks(column_profile(white, start_x, 20), distance=15, prominence=100)
n_orders = len(order_y)
traces = []
for y in order_y:
    traces.append(trace_order(white, y))

#----------------------------------------------------
#extract continuum, neon and nitrogen along each trace
#----------------------------------------------------

neon_raw = load(neon_file)
nitrogen_raw = load(nitrogen_file)
neon = neon_raw - bias
neon -= np.median(neon)
nitrogen = nitrogen_raw - bias
nitrogen -= np.median(nitrogen)
spec_white = np.array([extract(white, trace['coeffs']) for trace in traces])
spec_neon = np.array([extract(neon, trace['coeffs']) for trace in traces])
spec_nitrogen = np.array([extract(nitrogen, trace['coeffs']) for trace in traces])

#----------------------------------------------------
#find bright neon lines and the seed order's hand-identified lines
#----------------------------------------------------

centers = []
for i in range(n_orders):
    centers.append(find_lines(spec_neon[i], neon_raw, traces[i]['coeffs'], bright_prominence))

i_seed = int(np.argmin(np.abs(order_y - seed_y)))
seed_x = []
for x_guess in seed_guess_x:
    nearest = centers[i_seed][np.argmin(np.abs(centers[i_seed] - x_guess))]
    seed_x.append(nearest)
seed_x = np.array(seed_x)

#----------------------------------------------------
#number the orders: try every seed order number and keep the one whose lines fit
#----------------------------------------------------

def number_orders(seed_m):
    return seed_m + i_seed - np.arange(n_orders)

trial_rms = {}
trial_n = {}
for trial_m in range(n_orders, 80):
    matched, coeffs, resid = match_lines(number_orders(trial_m), centers, trial_m, seed_x, False)
    trial_n[trial_m] = len(matched)
    if len(matched) >= min_lines:
        trial_rms[trial_m] = np.std(resid)
    else:
        trial_rms[trial_m] = np.inf

seed_m = n_orders
for trial_m in trial_rms:
    if trial_rms[trial_m] < trial_rms[seed_m]:
        seed_m = trial_m
order_m = number_orders(seed_m)

for trial_m in range(seed_m - 3, seed_m + 4):
    print('seed order labeled m = %2d: %2d lines matched, rms %.4f nm' % (trial_m, trial_n[trial_m], trial_rms[trial_m]))
for y, m, trace in zip(order_y, order_m, traces):
    traced_x = np.arange(trace['x_lo'], trace['x_hi'])
    bend = np.ptp(np.polyval(trace['coeffs'], traced_x))
    print('order m = %2d  y(1500) = %4d  traced x %4d-%4d  rms %.2f px  bend %5.1f px' % (m, y, trace['x_lo'], trace['x_hi'], trace['rms'], bend))

#----------------------------------------------------
#wavelength solution from the bright lines
#----------------------------------------------------

matched, disp_coeffs, resid_nm = match_lines(order_m, centers, seed_m, seed_x, True)

#----------------------------------------------------
#refit with faint lines, each listed line paired to its nearest detected peak
#----------------------------------------------------

faint_centers = []
for i in range(n_orders):
    faint_centers.append(find_lines(spec_neon[i], neon_raw, traces[i]['coeffs'], faint_prominence))

x_pixels = np.arange(white.shape[1])
for iteration in range(3):
    matched = []
    for i, m in enumerate(order_m):
        if len(faint_centers[i]) == 0:
            continue
        order_wavelength = wavelength_at(x_pixels, m, disp_coeffs, True)
        for lam in neon_lines:
            x_predicted = np.argmin(np.abs(order_wavelength - lam))
            nearest = faint_centers[i][np.argmin(np.abs(faint_centers[i] - x_predicted))]
            close_enough = abs(nearest - x_predicted) < faint_tolerance
            on_trace = traces[i]['x_lo'] <= nearest <= traces[i]['x_hi']
            if close_enough and on_trace:
                matched.append((m, nearest, lam))
    matched = np.array(matched)
    disp_coeffs = fit_solution(matched[:, 1], matched[:, 0], matched[:, 2], True)

resid_nm = matched[:, 2] - wavelength_at(matched[:, 1], matched[:, 0], disp_coeffs, True)
resid_px = resid_nm / nm_per_pixel(matched[:, 1], matched[:, 0], disp_coeffs, True)
print('wavelength solution: %d neon lines in orders %d-%d   rms %.4f nm = %.2f px' % (len(matched), matched[:, 0].min(), matched[:, 0].max(), np.std(resid_nm), np.std(resid_px)))
for line, resid in zip(matched, resid_px):
    print('   m %2d  x %7.1f  %9.4f nm  resid %5.2f px' % (line[0], line[1], line[2], resid))
wavelength = np.array([wavelength_at(x_pixels, m, disp_coeffs, True) for m in order_m])

#----------------------------------------------------
#orders that contain na d
#----------------------------------------------------

na_orders = []
for i, m in enumerate(order_m):
    blue_end = wavelength[i][traces[i]['x_lo']]
    red_end = wavelength[i][traces[i]['x_hi']]
    if blue_end < na_d[0] and red_end > na_d[1]:
        na_orders.append(i)

for i in na_orders:
    x_d = np.array([np.argmin(np.abs(wavelength[i] - lam)) for lam in na_d])
    dispersion = nm_per_pixel(x_d[0], order_m[i], disp_coeffs, True)
    blue_end = wavelength[i][traces[i]['x_lo']]
    red_end = wavelength[i][traces[i]['x_hi']]
    in_order = (neon_lines > blue_end) & (neon_lines < red_end)
    near_na_d = np.abs(neon_lines - na_d.mean()) < 8
    nearby = neon_lines[in_order & near_na_d]
    d_separation_px = (na_d[1] - na_d[0]) / dispersion
    shift_2kms_px = na_d[0] * 2 / 3e5 / dispersion
    print('order %d: na d at x = %d and %d on %.0f ADU of continuum   dispersion %.5f nm/px   D2-D1 = %.0f px   2 km/s = %.2f px   neon within 8 nm: %s' % (order_m[i], x_d[0], x_d[1], spec_white[i][x_d[0]], dispersion, d_separation_px, shift_2kms_px, nearby))

#----------------------------------------------------
#na d order figures
#----------------------------------------------------

for i in na_orders:
    lit = (x_pixels >= traces[i]['x_lo']) & (x_pixels <= traces[i]['x_hi'])
    lam = wavelength[i][lit]
    lines_in_order = neon_lines[(neon_lines > lam.min()) & (neon_lines < lam.max())]
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(lam, spec_white[i][lit], 'k', lw=0.8)
    ax[0].set_ylabel('Continuum (ADU)')
    ax[0].set_title('Order %d, extracted over $\pm$%d pixels of the trace (dashed: Na D$_2$, D$_1$)' % (order_m[i], half_width), fontsize=10)
    ax[1].plot(lam, spec_neon[i][lit], 'k', lw=0.8)
    ax[1].set_yscale('symlog', linthresh=100)
    ax[1].set_ylim(-50, 1e5)
    ax[1].set_ylabel('Neon (ADU)')
    for line in lines_in_order:
        ax[1].text(line + 0.15, 0.97, '%.2f' % line, transform=ax[1].get_xaxis_transform(), ha='left', va='top', fontsize=7, rotation=90)
    ax[2].plot(lam, spec_nitrogen[i][lit], 'k', lw=0.8)
    ax[2].set_ylabel('Nitrogen (ADU)')
    ax[2].set_xlabel('Wavelength (nm)')
    for panel in ax:
        for line in na_d:
            panel.axvline(line, color='tab:orange', lw=1, ls='--', zorder=0)
        panel.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'order%d_spectra.png' % order_m[i]), dpi=200)
    plt.close()

#----------------------------------------------------
#all orders figure
#----------------------------------------------------

panels = [(spec_white, 'White light continuum', 200), (spec_neon, 'Neon lamp', 50), (spec_nitrogen, 'Nitrogen lamp', 20)]
fig, ax = plt.subplots(1, 3, figsize=(15, 6.5), sharey=True)
for panel, (spec, title, softening) in zip(ax, panels):
    stretched = np.arcsinh(np.clip(np.nan_to_num(spec), 0, None) / softening)
    panel.imshow(stretched, aspect='auto', origin='lower', cmap='gray', interpolation='nearest', extent=[0, white.shape[1], -0.5, n_orders - 0.5])
    panel.set_title(title)
    panel.set_xlabel('x (pixels)')
ax[0].set_yticks(np.arange(n_orders))
ax[0].set_yticklabels(['%d' % m for m in order_m], fontsize=7)
ax[0].set_ylabel('Order m')
for i in na_orders:
    x_d = [np.argmin(np.abs(wavelength[i] - lam)) for lam in na_d]
    ax[1].plot(x_d, [i, i], 'v', color='tab:orange', ms=6)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'extracted_orders.png'), dpi=200)
plt.close()

#----------------------------------------------------
#save extracted spectra
#----------------------------------------------------

trace_table = []
for m, trace in zip(order_m, traces):
    trace_table.append(np.r_[m, trace['coeffs'], trace['x_lo'], trace['x_hi']])
trace_table = np.array(trace_table)

hdus = [fits.PrimaryHDU(), fits.ImageHDU(wavelength, name='WAVE'), fits.ImageHDU(spec_white, name='WHITE'), fits.ImageHDU(spec_neon, name='NEON'), fits.ImageHDU(spec_nitrogen, name='NITROGEN'), fits.ImageHDU(trace_table, name='TRACES'), fits.ImageHDU(matched, name='LINES')]
hdus[0].header['HALFWID'] = (half_width, 'extraction half width (pixels)')
hdus[0].header['TRACECOL'] = ('m, cubic coeffs (high to low), x_lo, x_hi', 'TRACES columns')
hdus[0].header['DISPMOD'] = ('m*lam = P3(x) + m*P1(x)', 'wavelength solution form')
fits.HDUList(hdus).writeto(os.path.join('results', 'extracted_spectra_WATT.fits'), overwrite=True)
