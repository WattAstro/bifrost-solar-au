#----------------------------------------------------
#imports
#----------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import os
from astropy.io import fits
from scipy.signal import find_peaks, fftconvolve
from scipy.optimize import curve_fit, OptimizeWarning
import warnings
from scipy.ndimage import uniform_filter, uniform_filter1d, median_filter
from scipy.ndimage import shift as nd_shift

warnings.filterwarnings('ignore', category=OptimizeWarning)

#----------------------------------------------------
#files and settings
#----------------------------------------------------

data_dir = os.path.join('data', 'backup_data_1', 'solar_rv_run_1')
fig_dir = os.path.join('results', 'figures_solar')
os.makedirs(fig_dir, exist_ok=True)
neon_spectra_file = os.path.join('results', 'extracted_spectra_WATT.fits')
old_white_file = 'tickgood.2026-11-03.0015.fits'
old_blank_files = ['ticktwo.2026-11-03.0006.fits', 'tickgood.2026-11-03.0017.fits']

continuum_files = ['continuum.0001.fits', 'continuum.0002.fits']
helium_files = ['helium.0045.fits', 'helium.0046.fits', 'helium.0047.fits']
hydrogen_files = ['hydrogen.0048.fits', 'hydrogen.0049.fits', 'hydrogen.0050.fits']
pointings = {}
pointings['center'] = ['sun_center.0007.fits', 'sun_center.0008.fits', 'sun_center.0009.fits', 'sun_center.0010.fits', 'sun_center.0011.fits']
pointings['left'] = ['sun_left_limb.0003.fits', 'sun_left_limb.0004.fits', 'sun_left_limb.0005.fits', 'sun_left_limb.0006.fits']
pointings['right'] = ['sun_right_limb.0012.fits', 'sun_right_limb.0013.fits', 'sun_right_limb.0014.fits']
pointings['top'] = ['sun_top.0015.fits', 'sun_top.0016.fits', 'sun_top.0017.fits', 'sun_top.0018.fits']
pointings['bottom'] = ['sun_bottom.0019.fits', 'sun_bottom.0020.fits', 'sun_bottom.0021.fits', 'sun_bottom.0022.fits', 'sun_bottom.0023.fits']

data_dir_run2 = os.path.join('data', 'backup_data_2', 'solar_rv_run_2')
pointings_run2 = {}
pointings_run2['center'] = ['sun_center.0034.fits', 'sun_center.0035.fits', 'sun_center.0036.fits', 'sun_center.0037.fits']
pointings_run2['left'] = ['sun_left_limb.0024.fits', 'sun_left_limb.0025.fits', 'sun_left_limb.0026.fits', 'sun_left_limb.0027.fits', 'sun_left_limb.0028.fits']
pointings_run2['right'] = ['sun_right_limb.0029.fits', 'sun_right_limb.0030.fits', 'sun_right_limb.0031.fits', 'sun_right_limb.0032.fits', 'sun_right_limb.0033.fits']
pointings_run2['top'] = ['sun_top.0038.fits', 'sun_top.0039.fits', 'sun_top.0040.fits']
pointings_run2['bottom'] = ['sun_bottom.0041.fits', 'sun_bottom.0042.fits', 'sun_bottom.0043.fits', 'sun_bottom.0044.fits']

binning = 2
start_x = 800
step = 5
search = 3
min_height = 150
half_width = 4
c_kms = 299792.458
min_lamp_snr = 5
flux_order = 37
continuum_window = 51
chunk_size = 100
edge = 15
pad = 8
max_order = 46
shift_grid = np.arange(-5, 5.001, 0.02)
fit_half_width = 2.5
max_shift = 3
solar_range = [480, 656.8]
telluric_bands = [[759.0, 770.5], [686.4, 695.0]]
na_d_window = [587.8, 590.8]
r_sun_km = 695700
doppler_a = 2.851
doppler_b = -0.343
doppler_c = -0.474
p_range = [21.4, 24.5]

#----------------------------------------------------
#lamp lines (nm, air, nist asd)
#----------------------------------------------------

helium_lines = np.array([388.8648, 396.4729, 402.6191, 412.0812, 438.7929, 443.7551, 447.1479, 471.3146, 492.1931, 501.5678, 504.7738, 587.5621, 667.8151, 706.5190, 728.1349])
hydrogen_lines = np.array([410.1734, 434.0472, 486.1350, 656.2800])

#----------------------------------------------------
#image functions
#----------------------------------------------------

def load(name):
    return fits.getdata(os.path.join(data_dir, name)).astype(float)

def stack(names):
    return np.mean([load(name) for name in names], axis=0)

def column_profile(image, x, width):
    columns = image[:, x - width // 2:x + width // 2 + 1]
    return np.mean(columns, axis=1)

#----------------------------------------------------
#tracing functions (same walk as extract_spectra_WATT.py, scaled to 2x2 binning)
#----------------------------------------------------

def find_order_center(profile, y_guess):
    search_window = profile[y_guess - search:y_guess + search + 1]
    y_peak = y_guess - search + np.argmax(search_window)
    height = profile[y_peak] - np.min(profile[y_peak - 7:y_peak + 8])
    core = profile[y_peak - 2:y_peak + 3]
    core = core - np.min(core)
    centroid = y_peak - 2 + np.sum(np.arange(5) * core) / np.sum(core)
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
        if y_guess < 10 or y_guess > image.shape[0] - 10:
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
        clip_limit = max(3 * 1.4826 * np.median(np.abs(resid[keep])), 0.3)
        keep = np.abs(resid) < clip_limit
    trace = {}
    trace['coeffs'] = coeffs
    trace['x_lo'] = int(xs[keep].min())
    trace['x_hi'] = int(xs[keep].max())
    trace['rms'] = np.std(resid[keep])
    return trace

def trace_order(image, y_start):
    right_x, right_y = walk_along_order(image, y_start, 1)
    left_x, left_y = walk_along_order(image, y_start, -1)
    xs = np.array(left_x[::-1] + right_x)
    ys = np.array(left_y[::-1] + right_y)
    return fit_trace(xs, ys)

#----------------------------------------------------
#detector shift between two frames (2d cross correlation of the order pattern, blaze envelope breaks the order-spacing alias)
#----------------------------------------------------

def high_pass(image):
    return image - uniform_filter(image, 60)

def measure_image_shift(reference, image):
    a = high_pass(reference)[600:1150, 100:1550]
    b = high_pass(image)[600:1150, 100:1550]
    a = a - a.mean()
    b = b - b.mean()
    correlation = fftconvolve(b, a[::-1, ::-1], mode='same')
    iy, ix = np.unravel_index(np.argmax(correlation), correlation.shape)
    shift = {}
    shift['dy'] = iy - correlation.shape[0] // 2
    shift['dx'] = ix - correlation.shape[1] // 2
    return shift

#----------------------------------------------------
#extraction (aperture sum minus the inter-order background halfway to each neighbor)
#----------------------------------------------------

def aperture_geometry(i):
    xs = np.arange(traces[i]['x_lo'], traces[i]['x_hi'] + 1)
    y = np.polyval(traces[i]['coeffs'], xs)
    y_below = np.polyval(gap_coeffs[i], xs)
    y_above = np.polyval(gap_coeffs[i + 1], xs)
    offsets = np.arange(-half_width, half_width + 1)[:, None]
    geometry = {}
    geometry['x'] = xs
    geometry['rows'] = np.round(y).astype(int) + offsets
    geometry['below'] = np.round(y_below).astype(int) + np.array([-1, 0, 1])[:, None]
    geometry['above'] = np.round(y_above).astype(int) + np.array([-1, 0, 1])[:, None]
    geometry['fraction'] = (y - y_below) / (y_above - y_below)
    return geometry

def extract(image, i):
    geometry = apertures[i]
    xs = geometry['x']
    below = np.mean(image[geometry['below'], xs], axis=0)
    above = np.mean(image[geometry['above'], xs], axis=0)
    background = below + (above - below) * geometry['fraction']
    spectrum = np.full(image.shape[1], np.nan)
    spectrum[xs] = np.sum(image[geometry['rows'], xs], axis=0) - (2 * half_width + 1) * background
    return spectrum

#----------------------------------------------------
#trace every order in the continuum lamp and number them from the neon traces
#----------------------------------------------------

continuum = stack(continuum_files)
order_y, _ = find_peaks(column_profile(continuum, start_x, 10), distance=8, prominence=300)
traces = []
for y in order_y:
    trace = trace_order(continuum, y)
    if trace['x_hi'] - trace['x_lo'] > 300:
        traces.append(trace)

old_white = fits.getdata(os.path.join('data', 'FocusData', old_white_file)).astype(float) - np.mean([fits.getdata(os.path.join('data', 'FocusData', name)).astype(float) for name in old_blank_files], axis=0)
old_white = old_white.reshape(old_white.shape[0] // binning, binning, old_white.shape[1] // binning, binning).sum(axis=(1, 3))
image_shift = measure_image_shift(old_white, continuum)

with fits.open(neon_spectra_file) as hdul:
    neon_wave = hdul['WAVE'].data
    neon_traces = hdul['TRACES'].data
    neon_lines = hdul['LINES'].data

old_m = neon_traces[:, 0].astype(int)
old_y = np.array([np.polyval(row[1:5], binning * start_x + 0.5) / binning for row in neon_traces])
order_m = []
for trace in traces:
    y_now = np.polyval(trace['coeffs'], start_x)
    nearest = np.argmin(np.abs(old_y + image_shift['dy'] - y_now))
    if abs(old_y[nearest] + image_shift['dy'] - y_now) < 4:
        order_m.append(old_m[nearest])
    else:
        order_m.append(0)
order_m = np.array(order_m)
traces = [trace for trace, m in zip(traces, order_m) if m > 0]
order_m = order_m[order_m > 0]
n_orders = len(order_m)

print('continuum shifted by dx = %d, dy = %d binned px from the november white light frame' % (image_shift['dx'], image_shift['dy']))
for m, trace in zip(order_m, traces):
    print('order m = %2d  y(%d) = %6.1f  traced x %4d-%4d  rms %.2f px' % (m, start_x, np.polyval(trace['coeffs'], start_x), trace['x_lo'], trace['x_hi'], trace['rms']))

#----------------------------------------------------
#background rows halfway between neighboring orders
#----------------------------------------------------

trace_x = np.arange(continuum.shape[1])
trace_rows = np.array([np.polyval(trace['coeffs'], trace_x) for trace in traces])
gap_rows = [trace_rows[0] - (trace_rows[1] - trace_rows[0]) / 2]
for i in range(n_orders - 1):
    gap_rows.append((trace_rows[i] + trace_rows[i + 1]) / 2)
gap_rows.append(trace_rows[-1] + (trace_rows[-1] - trace_rows[-2]) / 2)
gap_coeffs = [np.polyfit(trace_x, rows, 3) for rows in gap_rows]
apertures = [aperture_geometry(i) for i in range(n_orders)]

#----------------------------------------------------
#extract the lamps
#----------------------------------------------------

helium = stack(helium_files)
hydrogen = stack(hydrogen_files)
spec_continuum = np.array([extract(continuum, i) for i in range(n_orders)])
spec_helium = np.array([extract(helium, i) for i in range(n_orders)])
spec_hydrogen = np.array([extract(hydrogen, i) for i in range(n_orders)])

#----------------------------------------------------
#wavelength solution functions, m * lambda = P3(x) + m * P1(x), x in binned pixels
#----------------------------------------------------

def solution_terms(x, m):
    x, m = np.broadcast_arrays(np.asarray(x, float), np.asarray(m, float))
    x_scaled = (x - 825) / 825
    m_scaled = (m - 34) / 4
    return np.array([np.ones_like(x_scaled), x_scaled, x_scaled ** 2, x_scaled ** 3, m_scaled, x_scaled * m_scaled]).T

def fit_solution(x, m, lam):
    m_lambda = np.asarray(m) * np.asarray(lam)
    return np.linalg.lstsq(solution_terms(x, m), m_lambda, rcond=None)[0]

def wavelength_at(x, m, coeffs):
    return solution_terms(x, m) @ coeffs / np.asarray(m, float)

def dispersion_at(x, m, coeffs):
    return wavelength_at(x + 0.5, m, coeffs) - wavelength_at(x - 0.5, m, coeffs)

def x_of(lam, m, coeffs):
    return np.interp(lam, wavelength_at(trace_x, m, coeffs), trace_x)

#----------------------------------------------------
#november neon solution in binned pixels
#----------------------------------------------------

neon_x = (neon_lines[:, 1] - 0.5) / binning
neon_m = neon_lines[:, 0]
neon_lam = neon_lines[:, 2]
neon_solution = fit_solution(neon_x, neon_m, neon_lam)
neon_resid = (neon_lam - wavelength_at(neon_x, neon_m, neon_solution)) / dispersion_at(neon_x, neon_m, neon_solution)
print('neon solution refit in binned pixels: %d lines, rms %.2f binned px' % (len(neon_x), np.std(neon_resid)))

#----------------------------------------------------
#measure helium and hydrogen line centers near their neon-predicted positions
#----------------------------------------------------

def line_center(spectrum, x_guess, window):
    x_lo = int(round(x_guess)) - window
    x_hi = int(round(x_guess)) + window + 1
    cut = np.nan_to_num(spectrum[x_lo:x_hi])
    k_peak = x_lo + np.argmax(cut)
    core = np.nan_to_num(spectrum[k_peak - 3:k_peak + 4])
    floor = np.median(np.nan_to_num(spectrum[x_lo - 10:x_hi + 10]))
    core = np.clip(core - floor, 0, None)
    noise = 1.4826 * np.median(np.abs(np.diff(np.nan_to_num(spectrum[x_lo - 10:x_hi + 10])))) / np.sqrt(2)
    center = k_peak - 3 + np.sum(np.arange(7) * core) / np.sum(core)
    return center, (spectrum[k_peak] - floor) / noise

lamp_lines = []
for spec_lamp, line_list, lamp_name in [(spec_helium, helium_lines, 'He I'), (spec_hydrogen, hydrogen_lines, 'H I')]:
    for i, m in enumerate(order_m):
        for lam in line_list:
            x_guess = x_of(lam, m, neon_solution) + image_shift['dx']
            if traces[i]['x_lo'] + 25 < x_guess < traces[i]['x_hi'] - 25:
                center, snr = line_center(spec_lamp[i], x_guess, 12)
                print('%s %8.3f  m %2d  neon-predicted x %7.1f  found %7.1f  offset %+6.2f  peak/noise %6.1f' % (lamp_name, lam, m, x_guess - image_shift['dx'], center, center - x_guess + image_shift['dx'], snr))
                lamp_lines.append({'lamp': lamp_name, 'lam': lam, 'm': m, 'x': center, 'offset': center - x_guess + image_shift['dx'], 'snr': snr})

#----------------------------------------------------
#shift the neon solution onto the new detector position with the helium and hydrogen lines
#----------------------------------------------------

good_lamp = [line for line in lamp_lines if line['snr'] > min_lamp_snr]
lamp_x = np.array([line['x'] for line in good_lamp])
lamp_m = np.array([line['m'] for line in good_lamp])
lamp_lam = np.array([line['lam'] for line in good_lamp])
lamp_offsets = np.array([line['offset'] for line in good_lamp])
trial_offsets = np.arange(3, 9, 0.01)
trial_rms = []
for trial in trial_offsets:
    joint_solution = fit_solution(np.r_[neon_x + trial, lamp_x], np.r_[neon_m, lamp_m], np.r_[neon_lam, lamp_lam])
    joint_resid = (np.r_[neon_lam, lamp_lam] - wavelength_at(np.r_[neon_x + trial, lamp_x], np.r_[neon_m, lamp_m], joint_solution)) / dispersion_at(np.r_[neon_x + trial, lamp_x], np.r_[neon_m, lamp_m], joint_solution)
    trial_rms.append(np.std(joint_resid))
x_offset = trial_offsets[np.argmin(trial_rms)]
solution = fit_solution(np.r_[neon_x + x_offset, lamp_x], np.r_[neon_m, lamp_m], np.r_[neon_lam, lamp_lam])
neon_resid = (neon_lam - wavelength_at(neon_x + x_offset, neon_m, solution)) / dispersion_at(neon_x + x_offset, neon_m, solution)
lamp_resid = (lamp_lam - wavelength_at(lamp_x, lamp_m, solution)) / dispersion_at(lamp_x, lamp_m, solution)
lamp_only_solution = fit_solution(lamp_x, lamp_m, lamp_lam)
lamp_only_resid = (lamp_lam - wavelength_at(lamp_x, lamp_m, lamp_only_solution)) / dispersion_at(lamp_x, lamp_m, lamp_only_solution)

print('joint fit: neon lines shifted by %+.2f binned px plus %d lamp lines   neon rms %.2f px   lamp rms %.2f px' % (x_offset, len(good_lamp), np.std(neon_resid), np.std(lamp_resid)))
for line, resid in zip(good_lamp, lamp_resid):
    print('   %s %8.3f  m %2d  x %7.1f  resid %+5.2f px' % (line['lamp'], line['lam'], line['m'], line['x'], resid))
helium_mean = np.mean([resid for line, resid in zip(good_lamp, lamp_resid) if line['lamp'] == 'He I'])
hydrogen_mean = np.mean([resid for line, resid in zip(good_lamp, lamp_resid) if line['lamp'] == 'H I'])
print('mean residual: He I %+.2f px, H I %+.2f px' % (helium_mean, hydrogen_mean))
print('lamp-only 6-term solution rms %.2f binned px' % np.std(lamp_only_resid))
wavelength = np.array([wavelength_at(trace_x, m, solution) for m in order_m])

#----------------------------------------------------
#extract every solar frame
#----------------------------------------------------

sun_spectra = {}
sun_flux = {}
i_flux = int(np.where(order_m == flux_order)[0][0])
for pointing, names in pointings.items():
    sun_spectra[pointing] = []
    sun_flux[pointing] = []
    for name in names:
        spectra = np.array([extract(load(name), i) for i in range(n_orders)])
        sun_spectra[pointing].append(spectra)
        sun_flux[pointing].append(np.nanmedian(spectra[i_flux]))
    print('%-7s median counts per column in m%d: %s' % (pointing, flux_order, ' '.join('%6.0f' % flux for flux in sun_flux[pointing])))

#----------------------------------------------------
#normalize each order by its own running continuum
#----------------------------------------------------

def normalize(spectrum, i):
    x_lo = traces[i]['x_lo']
    x_hi = traces[i]['x_hi'] + 1
    segment = spectrum[x_lo:x_hi]
    envelope = median_filter(segment, continuum_window, mode='nearest')
    envelope = uniform_filter1d(envelope, continuum_window // 2, mode='nearest')
    normalized = np.zeros_like(spectrum)
    normalized[x_lo:x_hi] = segment / envelope - 1
    return normalized

#----------------------------------------------------
#chunks of each order, labeled solar, telluric or unused by wavelength
#----------------------------------------------------

def chunk_kind(lam):
    for band in telluric_bands:
        if band[0] < lam < band[1]:
            return 'telluric'
    if solar_range[0] < lam < solar_range[1]:
        return 'solar'
    return 'unused'

chunks = []
for i, m in enumerate(order_m):
    if m > max_order:
        continue
    x_start = traces[i]['x_lo'] + edge
    x_stop = traces[i]['x_hi'] - edge
    for x0 in range(x_start, x_stop - chunk_size // 2, chunk_size):
        x1 = min(x0 + chunk_size, x_stop)
        x_mid = (x0 + x1) // 2
        lam = wavelength[i][x_mid]
        chunk = {}
        chunk['i'] = i
        chunk['m'] = m
        chunk['x0'] = x0
        chunk['x1'] = x1
        chunk['lam'] = lam
        chunk['kind'] = chunk_kind(lam)
        chunk['na_d'] = na_d_window[0] < lam < na_d_window[1]
        chunk['kms_per_px'] = c_kms * abs(dispersion_at(x_mid, m, solution)) / lam
        if chunk['kind'] != 'unused':
            chunks.append(chunk)

#----------------------------------------------------
#shift fitting: correlation of each chunk with the shifted center reference, averaged over chunks, gaussian fit to the peak
#----------------------------------------------------

def shifted_references(reference):
    library = []
    for chunk in chunks:
        normalized = normalize(reference[chunk['i']], chunk['i'])
        padded = normalized[chunk['x0'] - pad:chunk['x1'] + pad]
        shifted = np.array([nd_shift(padded, shift, order=3, mode='nearest')[pad:-pad] for shift in shift_grid])
        library.append(shifted)
    return library

def chunk_correlation(library, spectra):
    curves = []
    for chunk, shifted in zip(chunks, library):
        frame = normalize(spectra[chunk['i']], chunk['i'])[chunk['x0']:chunk['x1']]
        correlation = shifted @ frame / np.sqrt(np.sum(shifted ** 2, axis=1) * np.sum(frame ** 2))
        curves.append(correlation)
    return np.array(curves)

def gaussian(x, amplitude, center, sigma, floor):
    return floor + amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)

def best_shift(curves, use):
    total = np.mean(curves[use], axis=0)
    search_region = np.abs(shift_grid) <= max_shift
    k_peak = np.argmax(np.where(search_region, total, -np.inf))
    near_peak = np.abs(shift_grid - shift_grid[k_peak]) <= fit_half_width
    guess = [total[k_peak] - total[near_peak].min(), shift_grid[k_peak], 1.0, total[near_peak].min()]
    params, _ = curve_fit(gaussian, shift_grid[near_peak], total[near_peak], p0=guess, maxfev=10000)
    return params[1]

#----------------------------------------------------
#shift of every frame and every pointing stack against the disk center (center frames against the other four)
#----------------------------------------------------

use_solar = np.array([chunk['kind'] == 'solar' for chunk in chunks])
use_telluric = np.array([chunk['kind'] == 'telluric' for chunk in chunks])
use_na_d = np.array([chunk['na_d'] for chunk in chunks])
use_a_band = np.array([telluric_bands[0][0] < chunk['lam'] < telluric_bands[0][1] for chunk in chunks])
use_b_band = np.array([telluric_bands[1][0] < chunk['lam'] < telluric_bands[1][1] for chunk in chunks])
kms_solar = np.mean([chunk['kms_per_px'] for chunk in chunks if chunk['kind'] == 'solar'])
kms_na_d = np.mean([chunk['kms_per_px'] for chunk in chunks if chunk['na_d']])

center_library = shifted_references(np.mean(sun_spectra['center'], axis=0))

def measure(library, spectra):
    curves = chunk_correlation(library, spectra)
    result = {}
    result['solar'] = best_shift(curves, use_solar)
    result['telluric'] = best_shift(curves, use_telluric)
    result['na_d'] = best_shift(curves, use_na_d)
    result['v_solar'] = (result['solar'] - result['telluric']) * kms_solar
    result['v_na_d'] = (result['na_d'] - result['telluric']) * kms_na_d
    result['v_a_band'] = (result['solar'] - best_shift(curves, use_a_band)) * kms_solar
    result['v_b_band'] = (result['solar'] - best_shift(curves, use_b_band)) * kms_solar
    return result

frame_results = {}
stack_results = {}
stack_curves_for_plot = {}
for pointing, frames in sun_spectra.items():
    frame_results[pointing] = []
    for k, spectra in enumerate(frames):
        if pointing == 'center':
            others = [frame for j, frame in enumerate(frames) if j != k]
            library = shifted_references(np.mean(others, axis=0))
        else:
            library = center_library
        frame_results[pointing].append(measure(library, spectra))
    if pointing != 'center':
        stack_results[pointing] = measure(center_library, np.mean(frames, axis=0))
        stack_curves_for_plot[pointing] = chunk_correlation(center_library, np.mean(frames, axis=0))

print('velocity scale: %.2f km/s per px (solar chunks), %.2f km/s per px (na d)   chunks: %d solar, %d telluric, %d na d' % (kms_solar, kms_na_d, use_solar.sum(), use_telluric.sum(), use_na_d.sum()))
for pointing in pointings:
    for name, result in zip(pointings[pointing], frame_results[pointing]):
        print('%-26s solar %+6.3f px  telluric %+6.3f px  na d %+6.3f px   corrected v: solar %+6.2f  na d %+6.2f km/s' % (name, result['solar'], result['telluric'], result['na_d'], result['v_solar'], result['v_na_d']))

#----------------------------------------------------
#pointing means (error = frame scatter / sqrt(n))
#----------------------------------------------------

summary = {}
for pointing in pointings:
    summary[pointing] = {}
    for key in ['solar', 'telluric', 'na_d', 'v_solar', 'v_na_d', 'v_a_band', 'v_b_band']:
        values = np.array([result[key] for result in frame_results[pointing]])
        summary[pointing][key] = np.mean(values)
        summary[pointing][key + '_err'] = np.std(values, ddof=1) / np.sqrt(len(values))
    print('%-7s raw solar %+6.3f+-%.3f px  telluric %+6.3f+-%.3f px  corrected v solar %+6.2f+-%.2f km/s  na d %+6.2f+-%.2f km/s' % (pointing, summary[pointing]['solar'], summary[pointing]['solar_err'], summary[pointing]['telluric'], summary[pointing]['telluric_err'], summary[pointing]['v_solar'], summary[pointing]['v_solar_err'], summary[pointing]['v_na_d'], summary[pointing]['v_na_d_err']))

#----------------------------------------------------
#rotation from the limb pairs (left = leading = west limb from the orientation sheet)
#----------------------------------------------------

def half_difference(first, second, key):
    value = (summary[first][key] - summary[second][key]) / 2
    error = np.sqrt(summary[first][key + '_err'] ** 2 + summary[second][key + '_err'] ** 2) / 2
    return value, error

def doppler_rate(latitude_deg):
    s2 = np.sin(np.radians(latitude_deg)) ** 2
    return (doppler_a + doppler_b * s2 + doppler_c * s2 ** 2) * 1e-6

def expected_limb_velocity(p_deg, pair):
    if pair == 'east-west':
        latitude = p_deg
    else:
        latitude = 90 - p_deg
    return doppler_rate(latitude) * r_sun_km * np.cos(np.radians(latitude))

v_west_east, v_west_east_err = half_difference('left', 'right', 'v_solar')
v_top_bottom, v_top_bottom_err = half_difference('top', 'bottom', 'v_solar')
v_limb_mean = np.mean([summary[pointing]['v_solar'] for pointing in ['left', 'right', 'top', 'bottom']])
v_limb_mean_err = np.sqrt(np.sum([summary[pointing]['v_solar_err'] ** 2 for pointing in ['left', 'right', 'top', 'bottom']])) / 4
na_d_west_east, na_d_west_east_err = half_difference('left', 'right', 'v_na_d')
expected_ew = [expected_limb_velocity(p, 'east-west') for p in p_range]
expected_ns = [expected_limb_velocity(p, 'north-south') for p in p_range]
v_equator = doppler_rate(0) * r_sun_km

print('(v_left - v_right)/2 = %+.2f +- %.2f km/s   expected %.2f-%.2f km/s for P = %.0f-%.0f deg (equator %.2f km/s)' % (v_west_east, v_west_east_err, min(expected_ew), max(expected_ew), p_range[0], p_range[1], v_equator))
print('(v_top - v_bottom)/2 = %+.2f +- %.2f km/s   expected +-%.2f-%.2f km/s' % (v_top_bottom, v_top_bottom_err, min(expected_ns), max(expected_ns)))
print('mean of the four limbs relative to center = %+.2f +- %.2f km/s' % (v_limb_mean, v_limb_mean_err))
print('na d alone: (v_left - v_right)/2 = %+.2f +- %.2f km/s' % (na_d_west_east, na_d_west_east_err))
print('fraction of expected east-west signal: %.2f +- %.2f' % (v_west_east / np.mean(expected_ew), v_west_east_err / np.mean(expected_ew)))
for pointing, result in stack_results.items():
    print('%-7s stack: solar %+6.3f px  telluric %+6.3f px  corrected v %+6.2f km/s' % (pointing, result['solar'], result['telluric'], result['v_solar']))

#----------------------------------------------------
#telluric band check: east-west result with only the a band or only the b band as the instrument reference
#----------------------------------------------------

band_check = {}
for band_name, key in [('A band', 'v_a_band'), ('B band', 'v_b_band')]:
    band_check[band_name] = half_difference('left', 'right', key)
    print('%s only: (v_left - v_right)/2 = %+.2f +- %.2f km/s' % (band_name, band_check[band_name][0], band_check[band_name][1]))
band_systematic = abs(band_check['A band'][0] - band_check['B band'][0]) / 2
print('telluric reference systematic (half the a-b difference): %.2f km/s' % band_systematic)

#----------------------------------------------------
#instrument drift with time: telluric shift against frame number (bottom frames left out, they jump)
#----------------------------------------------------

drift_numbers = []
drift_shifts = []
for pointing in ['left', 'center', 'right', 'top']:
    for name, result in zip(pointings[pointing], frame_results[pointing]):
        drift_numbers.append(int(name.split('.')[1]))
        drift_shifts.append(result['telluric'])
drift_fit = np.polyfit(drift_numbers, drift_shifts, 1)
drift_scatter = np.std(np.array(drift_shifts) - np.polyval(drift_fit, drift_numbers))
print('telluric shift drift (frames 3-18): %+.3f px per frame, scatter about the line %.3f px' % (drift_fit[0], drift_scatter))
print('bottom frames sit %+.2f px above the extrapolated drift' % (summary['bottom']['telluric'] - np.polyval(drift_fit, 21)))

#----------------------------------------------------
#absolute zero point: na d in the disk center stack against the lamp solution
#----------------------------------------------------

i_na_d = int(np.where(order_m == 37)[0][0])
center_na_d = normalize(np.mean(sun_spectra['center'], axis=0)[i_na_d], i_na_d)
for lam_lab in [588.995, 589.592]:
    x_lab = x_of(lam_lab, 37, solution)
    window = np.arange(int(x_lab) - 10, int(x_lab) + 4)
    k_min = window[np.argmin(center_na_d[window])]
    near_min = np.arange(k_min - 3, k_min + 4)
    params, _ = curve_fit(gaussian, near_min.astype(float), center_na_d[near_min], p0=[-0.5, k_min, 1.5, 0.0], maxfev=10000)
    offset_px = params[1] - x_lab
    print('na d %.3f in the center stack: x = %.2f, lamp solution predicts %.2f, offset %+.2f px = %+.1f km/s' % (lam_lab, params[1], x_lab, offset_px, offset_px * kms_na_d))

#----------------------------------------------------
#second run (same pointings, same lamps) as a repeatability check, measured against the run 1 disk center
#----------------------------------------------------

run2_spectra = {}
run2_results = {}
run2_summary = {}
for pointing, names in pointings_run2.items():
    run2_spectra[pointing] = [np.array([extract(fits.getdata(os.path.join(data_dir_run2, name)).astype(float), i) for i in range(n_orders)]) for name in names]
    run2_results[pointing] = [measure(center_library, spectra) for spectra in run2_spectra[pointing]]
    velocities = np.array([result['v_solar'] for result in run2_results[pointing]])
    run2_summary[pointing] = {}
    run2_summary[pointing]['v_solar'] = np.mean(velocities)
    run2_summary[pointing]['v_solar_err'] = np.std(velocities, ddof=1) / np.sqrt(len(velocities))
    run2_summary[pointing]['telluric'] = np.mean([result['telluric'] for result in run2_results[pointing]])
    for name, result in zip(names, run2_results[pointing]):
        print('run 2 %-26s solar %+6.3f px  telluric %+6.3f px  corrected v %+6.2f km/s' % (name, result['solar'], result['telluric'], result['v_solar']))

run2_west_east = (run2_summary['left']['v_solar'] - run2_summary['right']['v_solar']) / 2
run2_west_east_err = np.sqrt(run2_summary['left']['v_solar_err'] ** 2 + run2_summary['right']['v_solar_err'] ** 2) / 2
center_offset = run2_summary['center']['v_solar'] - summary['center']['v_solar']
center_offset_err = np.sqrt(run2_summary['center']['v_solar_err'] ** 2 + summary['center']['v_solar_err'] ** 2)
run_difference = v_west_east - run2_west_east
run_difference_err = np.sqrt(v_west_east_err ** 2 + run2_west_east_err ** 2)
for pointing in pointings:
    print('%-7s run 1 %+6.2f +- %.2f km/s   run 2 %+6.2f +- %.2f km/s' % (pointing, summary[pointing]['v_solar'], summary[pointing]['v_solar_err'], run2_summary[pointing]['v_solar'], run2_summary[pointing]['v_solar_err']))
print('(v_left - v_right)/2: run 1 %+.2f +- %.2f, run 2 %+.2f +- %.2f km/s, difference %.2f +- %.2f km/s (%.1f sigma)' % (v_west_east, v_west_east_err, run2_west_east, run2_west_east_err, run_difference, run_difference_err, run_difference / run_difference_err))
print('run 2 disk center relative to run 1 disk center: %+.2f +- %.2f km/s (should be ~0)' % (center_offset, center_offset_err))

#----------------------------------------------------
#calibration check: known solar lines in the disk center stacks against the lamp solution (offset and stretch along x)
#----------------------------------------------------

solar_lines = {'H-beta': 486.1350, 'Fe I 495.76': 495.7596, 'Mg b4': 516.7321, 'Mg b2': 517.2684, 'Mg b1': 518.3604, 'Fe I 527.04': 527.0356, 'Fe I 532.80': 532.8039, 'Na D2': 588.9950, 'Na D1': 589.5924, 'Ca I 612.22': 612.2217, 'Ca I 616.22': 616.2173, 'Ca I 643.91': 643.9075, 'H-alpha': 656.2797}

def solar_line_offsets(spectra):
    positions = []
    offsets = []
    for lam in solar_lines.values():
        for i, m in enumerate(order_m):
            x_lamp = x_of(lam, m, solution)
            if not traces[i]['x_lo'] + 25 < x_lamp < traces[i]['x_hi'] - 25:
                continue
            normalized = normalize(spectra[i], i)
            window = np.arange(int(x_lamp) - 12, int(x_lamp) + 6)
            k_min = window[np.argmin(normalized[window])]
            near_min = np.arange(k_min - 3, k_min + 4)
            try:
                params, _ = curve_fit(gaussian, near_min.astype(float), normalized[near_min], p0=[normalized[k_min], k_min, 1.5, 0.0], maxfev=10000)
            except RuntimeError:
                continue
            if params[0] < -0.08 and 0.5 < abs(params[2]) < 6:
                positions.append(x_lamp)
                offsets.append(params[1] - x_lamp)
    return np.array(positions), np.array(offsets)

calibration_check = {}
for label, spectra in [('run 1 center', np.mean(sun_spectra['center'], axis=0)), ('run 1 bottom', np.mean(sun_spectra['bottom'], axis=0)), ('run 2 center', np.mean(run2_spectra['center'], axis=0)), ('run 2 top', np.mean(run2_spectra['top'], axis=0))]:
    positions, offsets = solar_line_offsets(spectra)
    slope, intercept = np.polyfit(positions, offsets, 1)
    calibration_check[label] = {'median': np.median(offsets), 'slope': slope * 1000, 'n': len(offsets)}
    print('%-13s solar lines vs lamp solution: median offset %+.2f px, stretch %+.2f px per 1000 px, %d lines' % (label, np.median(offsets), slope * 1000, len(offsets)))

#----------------------------------------------------
#figure: lamp frame with identified lines and the calibration residuals
#----------------------------------------------------

fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={'width_ratios': [1.3, 1]})
lamp_image = helium + hydrogen
low, high = np.percentile(lamp_image, [5, 99.8])
ax[0].imshow(np.arcsinh((lamp_image - low) / 50), origin='lower', cmap='gray', vmin=0, vmax=np.arcsinh((high - low) / 50))
for i in range(n_orders):
    xs = apertures[i]['x']
    ax[0].plot(xs, np.polyval(traces[i]['coeffs'], xs), color='tab:blue', lw=0.3, alpha=0.5)
for line in good_lamp:
    i = int(np.where(order_m == line['m'])[0][0])
    y = np.polyval(traces[i]['coeffs'], line['x'])
    if line['lamp'] == 'He I':
        color = 'tab:orange'
    else:
        color = 'tab:red'
    ax[0].plot(line['x'], y, 'o', mfc='none', mec=color, ms=9, mew=1.2)
    ax[0].text(line['x'] + 12, y + 6, '%.1f' % line['lam'], color=color, fontsize=6.5)
ax[0].set_ylim(450, 1200)
ax[0].set_xlabel('x (binned pixels)')
ax[0].set_ylabel('y (binned pixels)')
ax[0].set_title('Helium + hydrogen lamps with continuum traces (orange He I, red H I)', fontsize=10)
ax[1].plot(neon_lam, neon_resid, 's', color='0.6', ms=4, label='Ne (Nov 3), shifted %+.1f px' % x_offset)
for lamp_name, color in [('He I', 'tab:orange'), ('H I', 'tab:red')]:
    picked = np.array([line['lamp'] == lamp_name for line in good_lamp])
    ax[1].plot(lamp_lam[picked], lamp_resid[picked], 'o', color=color, ms=6, label=lamp_name)
ax[1].axhline(0, color='k', lw=0.8)
ax[1].set_xlabel('Wavelength (nm)')
ax[1].set_ylabel('Residual (binned pixels)')
ax[1].set_title('Joint solution: rms %.2f px (Ne), %.2f px (He, H)' % (np.std(neon_resid), np.std(lamp_resid)), fontsize=10)
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'solar_calibration.png'), dpi=200)
plt.close()

#----------------------------------------------------
#figure: pointing stacks in the o2 a band and at na d, plus the averaged correlation curves
#----------------------------------------------------

colors = {'center': 'k', 'left': 'tab:blue', 'right': 'tab:red', 'top': 'tab:green', 'bottom': 'tab:orange'}
zooms = [(29, [761.0, 765.0], r'O$_2$ A band (telluric), order 29'), (37, [588.6, 590.0], 'Na D, order 37')]
fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
for panel, (m, lam_range, title) in zip(ax[:2], zooms):
    i = int(np.where(order_m == m)[0][0])
    shown = (wavelength[i] > lam_range[0]) & (wavelength[i] < lam_range[1])
    for k, pointing in enumerate(pointings):
        stacked = normalize(np.mean(sun_spectra[pointing], axis=0)[i], i)
        panel.plot(wavelength[i][shown], stacked[shown] - 0.6 * k, color=colors[pointing], lw=1, label=pointing)
    panel.set_xlabel('Wavelength (nm, lamp solution)')
    panel.set_title(title, fontsize=10)
    panel.set_yticks([])
ax[0].set_ylabel('Normalized flux, offset')
ax[1].legend(fontsize=8, loc='lower right')
for line in [588.995, 589.592]:
    ax[1].axvline(line, color='0.5', ls='--', lw=0.8)
for pointing in pointings:
    if pointing == 'center':
        continue
    solar_curve = np.mean(stack_curves_for_plot[pointing][use_solar], axis=0)
    telluric_curve = np.mean(stack_curves_for_plot[pointing][use_telluric], axis=0)
    ax[2].plot(shift_grid, solar_curve / solar_curve.max(), color=colors[pointing], lw=1.2, label=pointing + ' solar')
    ax[2].plot(shift_grid, telluric_curve / telluric_curve.max(), color=colors[pointing], lw=1.2, ls='--')
ax[2].set_xlim(-3, 4)
ax[2].set_xlabel('Shift relative to disk center (binned pixels)')
ax[2].set_ylabel('Correlation / peak')
ax[2].set_title('Solar chunks (solid) and telluric chunks (dashed)', fontsize=10)
ax[2].legend(fontsize=8)
ax[2].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'solar_spectra_shifts.png'), dpi=200)
plt.close()

#----------------------------------------------------
#figure: frame by frame counts, raw shifts and corrected velocities
#----------------------------------------------------

fig, ax = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
for pointing in pointings:
    numbers = [int(name.split('.')[1]) for name in pointings[pointing]]
    solar_shift = [result['solar'] for result in frame_results[pointing]]
    telluric_shift = [result['telluric'] for result in frame_results[pointing]]
    velocity = [result['v_solar'] for result in frame_results[pointing]]
    ax[0].plot(numbers, sun_flux[pointing], 'o-', color=colors[pointing], label=pointing)
    ax[1].plot(numbers, solar_shift, 'o', color=colors[pointing], label=pointing + ' solar')
    ax[1].plot(numbers, telluric_shift, 'x', color=colors[pointing], ms=8)
    ax[2].plot(numbers, velocity, 'o', color=colors[pointing])
    mean = summary[pointing]['v_solar']
    error = summary[pointing]['v_solar_err']
    ax[2].fill_between([min(numbers) - 0.4, max(numbers) + 0.4], mean - error, mean + error, color=colors[pointing], alpha=0.2)
    ax[2].hlines(mean, min(numbers) - 0.4, max(numbers) + 0.4, color=colors[pointing])
ax[2].hlines(np.mean(expected_ew), 2.6, 6.4, color='tab:blue', ls=':', lw=1.5)
ax[2].hlines(-np.mean(expected_ew), 11.6, 14.4, color='tab:red', ls=':', lw=1.5)
ax[0].set_yscale('log')
ax[0].set_ylabel('Median counts per column, m%d' % flux_order)
ax[0].legend(fontsize=8, ncol=5)
ax[1].set_ylabel('Shift vs center (binned px)')
ax[1].set_title('Raw shifts: solar chunks (o) and telluric chunks (x)', fontsize=10)
ax[2].set_ylabel('Corrected velocity (km/s)')
ax[2].set_title('Solar minus telluric shift; dotted = expected limb velocity for P = %.0f-%.0f deg' % (p_range[0], p_range[1]), fontsize=10)
ax[2].set_xlabel('Frame number')
for panel in ax:
    panel.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'solar_frame_results.png'), dpi=200)
plt.close()

#----------------------------------------------------
#figure: corrected velocity of every pointing in both runs
#----------------------------------------------------

order_of_pointings = ['left', 'center', 'right', 'top', 'bottom']
positions = np.arange(len(order_of_pointings))
fig, ax = plt.subplots(figsize=(8, 4.5))
run1_values = [summary[pointing]['v_solar'] for pointing in order_of_pointings]
run1_errors = [summary[pointing]['v_solar_err'] for pointing in order_of_pointings]
run2_values = [run2_summary[pointing]['v_solar'] for pointing in order_of_pointings]
run2_errors = [run2_summary[pointing]['v_solar_err'] for pointing in order_of_pointings]
ax.errorbar(positions - 0.1, run1_values, yerr=run1_errors, fmt='o', color='k', capsize=3, label='Run 1 (frames 0003-0023)')
ax.errorbar(positions + 0.1, run2_values, yerr=run2_errors, fmt='s', color='tab:purple', capsize=3, label='Run 2 (frames 0024-0044)')
ax.plot([-0.3, 0.3], [np.mean(expected_ew), np.mean(expected_ew)], color='tab:blue', ls=':', lw=2, label='Expected limb velocity')
ax.plot([1.7, 2.3], [-np.mean(expected_ew), -np.mean(expected_ew)], color='tab:blue', ls=':', lw=2)
ax.axhline(0, color='0.5', lw=0.8)
ax.set_xticks(positions)
ax.set_xticklabels(['Left (west)', 'Center', 'Right (east)', 'Top', 'Bottom'])
ax.set_ylabel('Corrected velocity vs run 1 center (km/s)')
ax.set_title('Run 1: (v$_{left}$ - v$_{right}$)/2 = %+.2f $\pm$ %.2f km/s     Run 2: %+.2f $\pm$ %.2f km/s' % (v_west_east, v_west_east_err, run2_west_east, run2_west_east_err), fontsize=10)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'solar_run_comparison.png'), dpi=200)
plt.close()
