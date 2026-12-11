#----------------------------------------------------
#imports
#----------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import os
from astropy.io import fits

#----------------------------------------------------
#files and settings
#----------------------------------------------------

data_dir = os.path.join('data', 'FocusData')
fig_dir = os.path.join('results', 'figures')
spectra_file = os.path.join('results', 'extracted_spectra_WATT.fits')

white_file = 'tickgood.2026-11-03.0015.fits'
neon_file = 'EmissionNe.2026-11-03.0018.fits'
blank_files = ['ticktwo.2026-11-03.0006.fits', 'tickgood.2026-11-03.0017.fits']

half_width = 10
core_width = 2
min_peak = 80
kernel_dx = 150
seed_m = 36
seed_lam = np.array([602.9997, 607.4338, 609.6163, 612.8450, 614.3063, 616.3594, 621.7281, 626.6495])

#----------------------------------------------------
#target lines (h-beta is only located, not used: no neon lines in its order)
#----------------------------------------------------

targets = []
targets.append({'name': 'Na D$_2$', 'lam': 588.995, 'color': 'tab:orange'})
targets.append({'name': 'Na D$_1$', 'lam': 589.592, 'color': 'tab:orange'})
targets.append({'name': r'H$\alpha$', 'lam': 656.280, 'color': 'tab:red'})
dropped_targets = []
dropped_targets.append({'name': r'H$\beta$', 'lam': 486.135, 'color': 'tab:cyan'})

#----------------------------------------------------
#figure settings
#----------------------------------------------------

zoom_panels = [('Na D', 37, [588.995, 589.592], 'tab:orange'), ('Na D', 38, [588.995, 589.592], 'tab:orange'), (r'H$\alpha$', 34, [656.280], 'tab:red')]
labeled_orders = [34, 36, 37, 38, 41]
unlabeled_lines = [534.3283]
profile_x = 593
profile_orders = [35, 36, 37, 38, 39]
profile_highlight = 37
example_lines = [(37, 588.1895), (38, 588.1895), (33, 659.8953), (34, 659.8953)]

#----------------------------------------------------
#load extracted spectra, traces, matched neon lines
#----------------------------------------------------

with fits.open(spectra_file) as hdul:
    wave = hdul['WAVE'].data
    spec_white = hdul['WHITE'].data
    spec_neon = hdul['NEON'].data
    trace_table = hdul['TRACES'].data
    lines = hdul['LINES'].data

order_m = trace_table[:, 0].astype(int)
trace_coeffs = trace_table[:, 1:5]
trace_lo = trace_table[:, 5].astype(int)
trace_hi = trace_table[:, 6].astype(int)
x_pixels = np.arange(wave.shape[1])

row = {}
for i, m in enumerate(order_m):
    row[m] = i

line_m = lines[:, 0]
line_x = lines[:, 1]
line_lam = lines[:, 2]

#----------------------------------------------------
#load frames (bias and pedestal removed, same as the extraction)
#----------------------------------------------------

def load(name):
    return fits.getdata(os.path.join(data_dir, name)).astype(float)

bias = np.mean([load(name) for name in blank_files], axis=0)
white = load(white_file) - bias
white -= min(np.median(white[:200]), np.median(white[2400:]))
neon = load(neon_file) - bias
neon -= np.median(neon)

#----------------------------------------------------
#wavelength solution and trace functions (same form as extract_spectra_WATT.py)
#----------------------------------------------------

def solution_terms(x, m):
    x, m = np.broadcast_arrays(np.asarray(x, float), np.asarray(m, float))
    x_scaled = (x - 1650) / 1650
    m_scaled = (m - 34) / 4
    return np.array([np.ones_like(x_scaled), x_scaled, x_scaled ** 2, x_scaled ** 3, m_scaled, x_scaled * m_scaled]).T

def fit_solution(x, m, lam):
    m_lambda = np.asarray(m) * np.asarray(lam)
    return np.linalg.lstsq(solution_terms(x, m), m_lambda, rcond=None)[0]

def wavelength_at(x, m):
    m_lambda = solution_terms(x, m) @ solution
    return m_lambda / np.asarray(m, float)

def dispersion_at(x, m):
    return wavelength_at(x + 0.5, m) - wavelength_at(x - 0.5, m)

def x_of(lam, m):
    return np.interp(lam, wavelength_at(x_pixels, m), x_pixels)

def trace_y(m, x):
    return np.polyval(trace_coeffs[row[m]], x)

solution = fit_solution(line_x, line_m, line_lam)

#----------------------------------------------------
#line width functions
#----------------------------------------------------

def extract_window(m, x_center, aperture_half_width, pad=30):
    profile = []
    for x in range(x_center - pad, x_center + pad + 1):
        y = int(round(trace_y(m, x)))
        aperture = neon[y - aperture_half_width:y + aperture_half_width + 1, x]
        profile.append(np.mean(aperture))
    return np.array(profile)

def direct_fwhm(profile):
    background = np.median(np.r_[profile[:8], profile[-8:]])
    p = profile - background
    k_peak = np.argmax(p)
    half = p[k_peak] / 2
    left = k_peak
    while p[left] > half:
        left -= 1
    right = k_peak
    while p[right] > half:
        right += 1
    x_left = left + (half - p[left]) / (p[left + 1] - p[left])
    x_right = right - 1 + (p[right - 1] - half) / (p[right - 1] - p[right])
    return x_right - x_left, p[k_peak]

def weighted_mean_and_scatter(values, weights):
    mean = np.sum(weights * values) / weights.sum()
    scatter = np.sqrt(np.sum(weights * (values - mean) ** 2) / weights.sum())
    return mean, scatter

#----------------------------------------------------
#where each target falls
#----------------------------------------------------

placements = []
print('target placements')
for target in targets + dropped_targets:
    lam = target['lam']
    for i, m in enumerate(order_m):
        inside_order = wave[i][0] < lam < wave[i][-1]
        if not inside_order:
            continue
        x = x_of(lam, m)
        y = trace_y(m, x)
        on_trace = wave[i][trace_lo[i]] < lam < wave[i][trace_hi[i]]
        dispersion = dispersion_at(x, m)
        white_counts = spec_white[i][int(round(x))]
        blaze_fraction = white_counts / np.nanmax(spec_white[i][trace_lo[i]:trace_hi[i]])
        shift_2kms = lam * 2 / 2.998e5 / dispersion
        print('  %-10s %.3f nm  m = %d  x = %6.1f  y = %6.1f  on trace %s  dispersion %.5f nm/px  white %4.0f ADU (%.2f of order peak)  2 km/s = %.2f px' % (target['name'], lam, m, x, y, on_trace, dispersion, white_counts, blaze_fraction, shift_2kms))
        if on_trace and target in targets:
            placements.append({'name': target['name'], 'color': target['color'], 'lam': lam, 'm': m, 'x': x, 'y': y, 'dispersion': dispersion})

#----------------------------------------------------
#line widths and resolving power for every bright neon line
#----------------------------------------------------

widths = []
print('neon line widths (full = +-%d px aperture, core = +-%d px)' % (half_width, core_width))
for m, x, lam in lines:
    m = int(m)
    x_center = int(round(x))
    fwhm_full, peak = direct_fwhm(extract_window(m, x_center, half_width))
    fwhm_core, _ = direct_fwhm(extract_window(m, x_center, core_width))
    if peak < min_peak:
        continue
    dispersion = dispersion_at(x, m)
    r_full = lam / (fwhm_full * dispersion)
    r_core = lam / (fwhm_core * dispersion)
    widths.append({'m': m, 'x': x, 'fwhm_full': fwhm_full, 'fwhm_core': fwhm_core, 'R_full': r_full, 'R_core': r_core})
    print('  m %2d  x %6.1f  %8.4f nm  peak %6.0f  FWHM full %5.2f px  core %5.2f px  %.5f nm/px  R full %5.0f  core %5.0f' % (m, x, lam, peak, fwhm_full, fwhm_core, dispersion, r_full, r_core))

width_x = np.array([w['x'] for w in widths])
width_full = np.array([w['fwhm_full'] for w in widths])
width_core = np.array([w['fwhm_core'] for w in widths])
resolving_full = np.array([w['R_full'] for w in widths])
resolving_core = np.array([w['R_core'] for w in widths])

#----------------------------------------------------
#resolving power at each target (line widths from all orders, gaussian-weighted by distance in x)
#----------------------------------------------------

print('resolving power at targets')
for place in placements:
    weights = np.exp(-(width_x - place['x']) ** 2 / 2 / kernel_dx ** 2)
    n_effective = weights.sum() ** 2 / np.sum(weights ** 2)
    fw_full, sd_full = weighted_mean_and_scatter(width_full, weights)
    fw_core, sd_core = weighted_mean_and_scatter(width_core, weights)
    dlam_full = fw_full * place['dispersion']
    dlam_core = fw_core * place['dispersion']
    r_full = place['lam'] / dlam_full
    r_core = place['lam'] / dlam_core
    print('  %-10s m %d x %6.1f  %.1f effective lines  FWHM full %5.2f +- %.2f px = %.4f nm  R %5.0f +- %4.0f   core %5.2f +- %.2f px = %.4f nm  R %5.0f +- %4.0f' % (place['name'], place['m'], place['x'], n_effective, fw_full, sd_full, dlam_full, r_full, r_full * sd_full / fw_full, fw_core, sd_core, dlam_core, r_core, r_core * sd_core / fw_core))

#----------------------------------------------------
#colors by order and target label positions shared by the figures
#----------------------------------------------------

m_min = int(line_m.min())
color_list = plt.cm.viridis(np.linspace(0, 0.95, int(line_m.max()) - m_min + 1))
order_colors = {}
for k, color in enumerate(color_list):
    order_colors[m_min + k] = color

panel_label_x = []
for name, m, lams, color in zoom_panels:
    panel_label_x.append(np.mean([x_of(lam, m) for lam in lams]))

#----------------------------------------------------
#figure 1: labeled echellogram (white light orders, neon lines, targets)
#----------------------------------------------------

y_lo = 1040
y_hi = 2370
image_extent = [0, white.shape[1], y_lo, y_hi]
white_stretch = np.arcsinh(np.clip(white[y_lo:y_hi], 0, None) / 150)
neon_stretch = np.arcsinh(np.clip(neon[y_lo:y_hi] + 0.03 * white[y_lo:y_hi], 0, None) / 40)

fig, ax = plt.subplots(2, 1, figsize=(11, 9.2), sharex=True)
ax[0].imshow(white_stretch, origin='lower', cmap='gray', aspect='auto', extent=image_extent)
ax[1].imshow(neon_stretch, origin='lower', cmap='gray', aspect='auto', extent=image_extent)

for i, m in enumerate(order_m):
    traced_x = np.arange(trace_lo[i], trace_hi[i])
    ax[0].plot(traced_x, trace_y(m, traced_x), color='tab:green', lw=0.4, alpha=0.6)
    if m % 2 == 0:
        ax[0].text(trace_lo[i] - 25, trace_y(m, trace_lo[i] - 25), '%d' % m, color='yellow', fontsize=6.5, ha='right', va='center', clip_on=True)
    else:
        ax[0].text(trace_hi[i] + 25, trace_y(m, trace_hi[i] + 25), '%d' % m, color='yellow', fontsize=6.5, ha='left', va='center', clip_on=True)

for m, x, lam in lines:
    y = trace_y(int(m), x)
    ax[1].plot(x, y, 'o', mfc='none', mec='tab:green', ms=7, mew=0.8)
    if int(m) in labeled_orders and lam not in unlabeled_lines:
        ax[1].text(x, y + 12, '%.2f' % lam, color='tab:green', fontsize=5.5, ha='center', va='bottom')

for panel in ax:
    for place in placements:
        panel.plot(place['x'], place['y'] - 17, 'v', color=place['color'], ms=6)
    for (name, m, lams, color), x in zip(zoom_panels, panel_label_x):
        panel.text(x, trace_y(m, x) - 30, '%s, m = %d' % (name, m), color=color, fontsize=8, ha='center', va='top', fontweight='bold')
    panel.set_ylabel('y (pixels)')

ax[0].set_title('(a) White light continuum: traced orders and order numbers (even m at left end, odd m at right end)', fontsize=10)
ax[1].set_title('(b) Neon lamp (faint white light added to show the orders): lines used in the wavelength solution (circles, labeled in m = 34, 36, 37, 38, 41)', fontsize=10)
ax[1].set_xlabel('x (pixels)')
ax[0].set_ylim(y_lo, y_hi)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'echellogram_labeled.png'), dpi=200)
plt.close()

#----------------------------------------------------
#figure 2: order identification (seed order lines, m*lambda collapse)
#----------------------------------------------------

fig = plt.figure(figsize=(11, 7.5))
ax_seed = fig.add_subplot(2, 1, 1)
ax_seed.plot(x_pixels, spec_neon[row[seed_m]], 'k', lw=0.7)
ax_seed.set_yscale('symlog', linthresh=100)
ax_seed.set_ylim(-30, 3e5)
for lam in seed_lam:
    ax_seed.text(x_of(lam, seed_m), 4e4, '%.2f' % lam, rotation=90, fontsize=8, ha='center', va='bottom', color='tab:blue')
ax_seed.set_xlim(0, wave.shape[1])
ax_seed.set_xlabel('x (pixels)')
ax_seed.set_ylabel('Neon (ADU)')
ax_seed.set_title('(a) Seed order (y = 1889 at x = 1500): eight neon lines identified by their spacing pattern against the NIST list', fontsize=10)

for k, offset in enumerate([-1, 0, 1]):
    panel = fig.add_subplot(2, 3, 4 + k)
    for m, x, lam in lines:
        panel.plot(x, (m + offset) * lam, 'o', color=order_colors[int(m)], ms=4)
    m_lambda = (line_m + offset) * line_lam
    cubic_in_x = np.polyval(np.polyfit(line_x, m_lambda, 3), line_x)
    spread = np.std(m_lambda - cubic_in_x)
    print('order numbering offset %+d: m*lambda scatter about a cubic in x %.2f nm' % (offset, spread))
    if offset == 0:
        panel.set_title('adopted numbering: scatter %.1f nm' % spread, fontsize=9)
    else:
        panel.set_title('order numbers %+d: scatter %.0f nm' % (offset, spread), fontsize=9)
    panel.set_xlabel('x (pixels)')
    if k == 0:
        panel.set_ylabel(r'm $\lambda$ (nm)')

order_scale = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(line_m.min(), line_m.max()))
fig.subplots_adjust(left=0.07, right=0.88, hspace=0.45, wspace=0.28, top=0.95, bottom=0.08)
fig.colorbar(order_scale, cax=fig.add_axes([0.9, 0.08, 0.015, 0.36]), label='adopted order m')
plt.savefig(os.path.join(fig_dir, 'order_identification.png'), dpi=200)
plt.close()

#----------------------------------------------------
#figure 3: target zooms (neon image with trace and aperture, extracted spectra)
#----------------------------------------------------

fig, ax = plt.subplots(2, 3, figsize=(12, 6.5), gridspec_kw={'height_ratios': [1, 1.1]})
for k, (name, m, lams, color) in enumerate(zoom_panels):
    i = row[m]
    x_center = int(round(panel_label_x[k]))
    y_center = int(round(trace_y(m, x_center)))
    x_start = max(x_center - 450, 0)
    x_end = min(x_center + 450, wave.shape[1])
    y_start = y_center - 80
    y_end = y_center + 81

    ax_image = ax[0, k]
    cutout = neon[y_start:y_end, x_start:x_end] + 0.15 * white[y_start:y_end, x_start:x_end]
    ax_image.imshow(np.arcsinh(np.clip(cutout, 0, None) / 30), origin='lower', cmap='gray', aspect='auto', extent=[x_start, x_end, y_start, y_end])
    cutout_x = np.arange(x_start, x_end)
    ax_image.plot(cutout_x, trace_y(m, cutout_x) + half_width, color=color, lw=0.6, ls='--')
    ax_image.plot(cutout_x, trace_y(m, cutout_x) - half_width, color=color, lw=0.6, ls='--')
    for neighbor_m in [m - 1, m, m + 1]:
        if neighbor_m in row:
            ax_image.text(x_start + 8, trace_y(neighbor_m, x_start + 8), 'm = %d' % neighbor_m, color='yellow', fontsize=7, va='center', clip_on=True)
    for lam in lams:
        x_target = x_of(lam, m)
        ax_image.plot(x_target, trace_y(m, x_target) + 2 * half_width, 'v', color=color, ms=6)
    for mm, x, lam in lines:
        if mm == m and x_start < x < x_end:
            ax_image.text(x, trace_y(m, x) - 2 * half_width, '%.2f' % lam, color='tab:green', fontsize=7, ha='center', va='top')
    ax_image.set_xlim(x_start, x_end)
    ax_image.set_ylim(y_start, y_end)
    ax_image.set_title('%s in order %d' % (name, m), fontsize=10)
    ax_image.set_xlabel('x (pixels)')

    shown = (x_pixels >= max(x_start, trace_lo[i])) & (x_pixels < min(x_end, trace_hi[i]))
    shown_wave = wave[i][shown]
    ax_spec = ax[1, k]
    ax_spec.plot(shown_wave, spec_neon[i][shown], 'k', lw=0.7)
    ax_spec.set_yscale('symlog', linthresh=50)
    ax_spec.set_ylim(-20, 2e5)
    ax_white = ax_spec.twinx()
    ax_white.plot(shown_wave, spec_white[i][shown], color='0.6', lw=0.8)
    ax_white.set_ylim(0, 1.3 * np.nanmax(spec_white[i][shown]))
    ax_white.tick_params(labelsize=7, colors='0.4')
    for lam in lams:
        ax_spec.axvline(lam, color=color, lw=1, ls='--')
    for mm, x, lam in lines:
        if mm == m and shown_wave.min() < lam < shown_wave.max():
            ax_spec.text(lam, 1.2e5, '%.2f' % lam, color='tab:green', fontsize=7, rotation=90, ha='right', va='top')
    ax_spec.set_xlabel('Wavelength (nm)')
    if k == 0:
        ax_spec.set_ylabel('Neon (ADU, black)')
        ax_image.set_ylabel('y (pixels)')
    if k == len(zoom_panels) - 1:
        ax_white.set_ylabel('White light (ADU, gray)', color='0.4')

plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'target_zooms.png'), dpi=200)
plt.close()

#----------------------------------------------------
#figure 4: reduction (cross-dispersion profile and aperture, solution residuals)
#----------------------------------------------------

resid_px = []
for m, x, lam in lines:
    resid_px.append((lam - wavelength_at(x, m)) / dispersion_at(x, m))
resid_px = np.array(resid_px)

profile = np.mean(white[:, profile_x - 5:profile_x + 6], axis=1)
profile_y = np.arange(int(trace_y(max(profile_orders), profile_x)) - 25, int(trace_y(min(profile_orders), profile_x)) + 25)
profile_top = profile[profile_y].max()

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(profile_y, profile[profile_y], 'k', lw=0.9)
for m in profile_orders:
    y_order = trace_y(m, profile_x)
    if m == profile_highlight:
        ax[0].axvspan(y_order - half_width, y_order + half_width, color='tab:orange', alpha=0.5, lw=0)
    else:
        ax[0].axvspan(y_order - half_width, y_order + half_width, color='0.85', alpha=0.6, lw=0)
    ax[0].text(y_order, 1.04 * profile_top, 'm = %d' % m, ha='center', fontsize=8)
ax[0].set_ylim(0, 1.12 * profile_top)
ax[0].set_xlabel('y (pixels)')
ax[0].set_ylabel('White light (ADU)')
ax[0].set_title('(a) Cross-dispersion cut at x = %d (Na D in m = %d), $\\pm$%d px apertures' % (profile_x, profile_highlight, half_width), fontsize=10)

for m in np.unique(line_m):
    in_order = line_m == m
    ax[1].plot(line_x[in_order], resid_px[in_order], 'o', color=order_colors[int(m)], ms=5, label='%d' % m)
for place in placements:
    ax[1].axvline(place['x'], color=place['color'], lw=0.8, ls=':')
ax[1].axhline(0, color='k', lw=0.6)
ax[1].set_xlim(0, wave.shape[1])
ax[1].set_xlabel('x (pixels)')
ax[1].set_ylabel('Residual (pixels)')
ax[1].set_title('(b) Wavelength solution residuals, %d lines, rms %.2f px' % (len(lines), np.std(resid_px)), fontsize=10)
ax[1].legend(title='m', fontsize=7, title_fontsize=8, ncol=2, loc='upper left')
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'reduction_steps.png'), dpi=200)
plt.close()

#----------------------------------------------------
#figure 5: line images across the field and resolving power vs x
#----------------------------------------------------

fig = plt.figure(figsize=(12, 7.5))
for k, (m, lam) in enumerate(example_lines):
    this_line = (line_m == m) & (np.abs(line_lam - lam) < 1e-3)
    x_line = int(round(line_x[this_line][0]))
    y_line = int(round(trace_y(m, line_x[this_line][0])))
    panel = fig.add_subplot(2, 4, k + 1)
    panel.imshow(neon[y_line - 25:y_line + 26, x_line - 25:x_line + 26], origin='lower', cmap='gray', extent=[-25.5, 25.5, -25.5, 25.5])
    panel.axhline(half_width + 0.5, color='tab:orange', lw=0.7, ls='--')
    panel.axhline(-half_width - 0.5, color='tab:orange', lw=0.7, ls='--')
    panel.set_title('%.2f nm, m = %d, x = %d' % (lam, m, x_line), fontsize=9)
    panel.set_xlabel(r'$\Delta$x (pixels)')
    if k == 0:
        panel.set_ylabel(r'$\Delta$y (pixels)')

panel = fig.add_subplot(2, 1, 2)
panel.plot(width_x, resolving_full, 'o', color='k', ms=5, label=r'full aperture ($\pm$%d px, used)' % half_width)
panel.plot(width_x, resolving_core, 's', mfc='none', mec='0.5', ms=5, label=r'core aperture ($\pm$%d px)' % core_width)
for place in placements:
    panel.axvline(place['x'], color=place['color'], lw=1, ls=':')
for (name, m, lams, color), x in zip(zoom_panels, panel_label_x):
    panel.text(x, 14200, '%s\nm = %d' % (name, m), color=color, fontsize=8, ha='center', va='top')
panel.set_xlim(0, wave.shape[1])
panel.set_ylim(0, 15000)
panel.set_xlabel('x (pixels)')
panel.set_ylabel(r'R = $\lambda$ / $\Delta\lambda_{FWHM}$')
panel.legend(fontsize=8, loc='lower left')
panel.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'resolving_power.png'), dpi=200)
plt.close()
