# Measuring the AU with the Bifrost Echelle: Characterization and the Instrumental Error Floor

Code for **"Measuring the Astronomical Unit with an Echelle Spectrograph and H-α Solar Imaging: Instrument Characterization and Limits"** (J. Watt, L. Scalabrin, A. Olivier, 2026, AST4930 Astronomical Instrumentation, University of Florida). The final manuscript and poster are in [`paper/`](paper/).

The project set out to measure the astronomical unit from three solar observables. The Doppler velocity of the limbs gives v, sunspot tracking gives the rotation period P, and full-disk imaging gives the angular radius α, so that R☉ = vP/2π and d = R☉ / sin α. The velocity was the demanding step, since a 2 km/s limb velocity moves a line by only **0.42 px** on Bifrost, a fiber-fed, slitless echelle (79 gr/mm R2 echelle, F2 prism cross-disperser, SBIG STF-8300). This repository holds the full Python pipeline from component characterization to the final AU, and its emphasis is on how we evaluated the spectrograph's systematic errors and showed that, as assembled, it **cannot** measure solar rotation.

## How the error floor was established

1. **Characterize every component against its specification.** The fiber NA (0.16) means the beam is 130 mm wide at the 400 mm collimator, whose 25 mm clear aperture passes only 3.4% of the pupil. The blaze peaks of the echellogram give mλ_blaze = 22,078 ± 22 nm, or 79.8 gr/mm against a catalog 79. The prism indices sit 0.02–0.03 below F2, and the camera gain is 0.374 e⁻/ADU.
2. **Measure the delivered resolving power.** Neon line images change from compact spots at x < 600 to coma-like blobs beyond x ≈ 800, so R falls from ~11,000 to ~4,000, 3.5–9× below the Zemax prediction. The 2D wavelength solution reaches 1.06 px rms over 37 lines.
3. **Reference every velocity to the atmosphere.** Shifts between pointings in the professor's backup solar runs were 0.5–2 px, larger than the signal, and they appear identically in the telluric O₂ A and B bands, which carry no solar Doppler shift. Velocities are therefore measured differentially, v = c(Δx_sun − Δx_tel) / (λ / (dλ/dx)), from 158 cross-correlated 100 px chunks.
4. **Validate the estimator by injection.** The χ² minimum of the correlation recovered an injected 0.22 px shift as 0.08 px, because the limb correlation curves are double-peaked. A Gaussian fit to the chunk-averaged correlation recovers injected 0.22 and 0.50 px shifts to within 0.04 px, and it is the adopted estimator.
5. **Repeat the measurement.** Run 1 alone gives (v_W − v_E)/2 = **+0.62 ± 0.33 km/s**, a 1.9σ result with the right sign. Run 2, reduced identically, gives **−1.62 ± 0.26 km/s**, and its disk center sits 2.27 km/s from run 1's when it should agree. The runs differ by **2.24 ± 0.42 km/s (5.3σ)**.
6. **Find the cause.** Against the lamp solution, the solar lines are both shifted and stretched by 1.7–3.0 px per 1000 px, while the telluric bands only sample x ≈ 550–1050 and so can remove a shift but not a stretch. A shift plus stretch follows from the beam angle changing with fiber illumination, and the camera and fiber were seen to move on the bench. Line-shape changes alone reach 0.1 px (0.9 km/s), and photon noise sets 0.5 km/s per disk-center frame, so stacking more frames does not help.

**Conclusion.** The instrument's systematic floor (~2.2 km/s) exceeds the ~1.7 km/s synodic limb velocity, so we report **no detection** and no spectroscopic AU. The fixes are rigid camera and fiber mounts, a slit or fiber scrambler, lamp light injected alongside the Sun, and alternating east–west pointings.

**The AU.** Substituting the Snodgrass & Ulrich (1990) Doppler velocity at −14.9° for our own, the H-α period (P_syn = 27.74 ± 0.46 d) and angular radius (963.1″ from f = 400 mm) give **AU = 1.000 ± 0.017 (stat) ± 0.027 (sys)**. The length scale is borrowed, and the dominant term is the 2.5% difference between spot and plasma rotation. The H-α measurements come from [WattAstro/halpha-sunspot-rotation](https://github.com/WattAstro/halpha-sunspot-rotation).

## Pipeline

Run everything from the repository root.

| Step | Script | Input | Output |
|---|---|---|---|
| 1 | `characterization/camera_calibration.py` | bias, dark, flat frames | gain (PTC), read noise, bias structure, dark current (stdout → `results/camera_calibration.txt`) |
| 2 | `characterization/bifrost_design.py` | design angles | free spectral range, dispersion, plate scale, R per order → `results/bifrost_properties.csv` |
| 3 | `spectrograph/focus_analysis.py` | through-focus white-light frames, neon | through-focus curve, focus comparison, calibration frames (`results/focus_results.txt`) |
| 4 | `spectrograph/extract_spectra.py` | best-focus white light + neon | 31 traced orders, order identification, 2D wavelength solution, `results/extracted_spectra_WATT.fits` |
| 5 | `spectrograph/target_orders.py` | extracted spectra + neon | labeled echellogram, Na D / H-α placement, resolving power vs. x (`results/target_results.txt`) |
| 6 | `spectrograph/solar_rv.py` | backup solar runs 1 and 2, He/H lamps | re-traced orders, telluric-referenced velocities, injection test, run comparison (`results/solar_rv_results.txt`, `results/figures_solar/`) |
| 7 | `au/au_analysis.py` | step 4 + the H-α repo results | AU, error budget, component checks (`results/au_results.txt`, `angular_size_au.png`) |
| — | `figures/make_instrument_fig.py` | Zemax layouts + bench photos | `results/figures/instrument.png` |

Step 7 expects `halpha-sunspot-rotation` cloned next to this repository. Printed results go to stdout, and the committed `results/*.txt` files are those logs. `zemax/` holds the OpticStudio models of the as-built and idealized Bifrost.

## Data

No raw frames are included. The solar runs are instructor-provided backup observations, since weather prevented our own run. The scripts expect:

```
data/FocusData/        # bench frames, 3 Nov 2026: through-focus white light (tick*.fits), EmissionNe, ContinuumN, blanks
data/backup_data_1/solar_rv_run_1/   # frames 0003-0023 + continuum, helium 0045-47, hydrogen 0048-50
data/backup_data_2/solar_rv_run_2/   # frames 0024-0044
data/camera_calib/     # bias_lja / dark_lja / realflat_lja .fits
data/instrument_images/  # Zemax layout screenshots and bench photos for the instrument figure
```

## Requirements

Python ≥ 3.10 with numpy, scipy, pandas, matplotlib, astropy, and Pillow (`requirements.txt`). Step 7 also needs the H-α repository's requirements. Every script was rerun from this layout with Python 3.11, and all text results, the extracted-spectra FITS file, the AU result, and all 18 figures came out identical to the original project outputs.

## Citation

```bibtex
@misc{watt2026bifrost,
  author = {Watt, James and Scalabrin, Lily and Olivier, Allison},
  title  = {Measuring the Astronomical Unit with an Echelle Spectrograph and H$\alpha$ Solar Imaging: Instrument Characterization and Limits},
  year   = {2026},
  note   = {AST4930 Astronomical Instrumentation, University of Florida}
}
```

We thank Professor Hoadley and TA Zoe Yates, and the UF Department of Astronomy for the Bifrost spectrograph, the laboratory components, and the backup solar data.

© 2026 James R. Watt. Released under the MIT License.
