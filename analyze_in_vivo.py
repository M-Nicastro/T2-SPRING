"""Figures and tables of the in-vivo experiments (Section 3.2).

Reads the reconstructions of run_in_vivo.py from <results_dir>/in_vivo/tau_<tau> and writes to <figures_dir>/in_vivo:
  - fig5_t20_t2_b1_maps_<tau>.png        Figure 5: initial (T2^(0)) and final T2 maps of every method and B1+ map
                                          of T2-SPRING, test dataset;
  - fig6_t2_test_retest_<tau>.png        Figure 6: T2 maps of the test and retest datasets and test-retest rSD;
  - table3_<tau>.txt                     Table 3 (T2 and rSD, median [Q1, Q3] in WM and GM; goodness of fit chi^2,
                                          Eq. 23) and the values quoted in Section 3.2 (mean of the test and retest
                                          medians and deviation from the literature, B1+ of T2-SPRING);
  - fig7a_chi2_map_<tau>.png             Figure 7a: chi^2 map of the reference LR image, test dataset (Eq. 22);
  - fig7b_chi2_per_echo_<tau>.png        Figure 7b: chi^2_n per echo in WM and GM, test and retest (Eq. 24).
The literature reference values are WM 75 ms and GM 83 ms (Bojorquez et al., 2017).

Usage:
    python analyze_in_vivo.py                  # tau_rho = 1e-2, as in the article
"""
import argparse
import os

import numpy as np
import torch as tc
import cmcrameri.cm as cmc

from utils import (METHODS, METHOD_NAMES, METHOD_TITLES, IN_VIVO_DATASETS, read_nifti, get_paths, require,
                   results_folder, method_folder, figures_folder,
                   coerce_mask_shape, load_navia_colormap, fmt_quartiles, plot_ortho_groups, plot_ortho_maps,
                   plot_chi2_per_echo, plot_test_retest)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--taus_pd', type=float, default=1e-2, help='tau_rho of the reconstructions to analyze')
args = parser.parse_args()

# ---- settings -------------------------------------------------------------------------------------------------
taus_pd = args.taus_pd
save_mode = True                # save the figures (False: show them)
recon_root = results_folder('in_vivo', taus_pd, create=False)
experiments = (0, 1)            # indices of IN_VIVO_DATASETS: test, retest
invivo = get_paths()['invivo']           # in-vivo files, set in paths.json

output_dir = figures_folder('in_vivo')

offset = (15, 4, 11)            # slice offsets of the axial, coronal and sagittal views
T2_REF = {'WM': 75.0, 'GM': 83.0}        # literature T2 at 3 T [ms] (Bojorquez et al., 2017)

# view labels with the encoding directions of the reference (transverse) LR image: FE anterior-posterior, PE
# left-right (rotation axis), SE superior-inferior; only for this image do the planes coincide with the axial,
# coronal and sagittal planes
VIEW_LABELS = ('Axial (FE–PE)', 'Coronal (PE–SE)', 'Sagittal (FE–SE)')
FIG = dict(view_labels=VIEW_LABELS, flip_axis1=True, col_width_in=2.0, col_title_fontsize=10)

# color maps: log-processed Navia for T2 (Fuderer et al., 2025), cyclic vikO for B1+ (Crameri, 2018)
t2clim = (40., 140.)
cmap_t2 = load_navia_colormap(apply_log=True, lo_lev=t2clim[0], up_lev=t2clim[1], name='log_navia_T2')
b1clim = (0.7, 1.2)
cmap_b1 = cmc.vikO
rsd_clim = (0., 5.)                      # Figure 6 [%]
chi2_clim = (1., 16.)                    # Figure 7a

# notation of the article: maps in bold italic (\bm{T_2}, \widehat{\bm{B_1^+}}), scalars T_2, B_1^+
T2_HAT = r'$\widehat{\mathbfit{T}_\mathbf{2}}$'
T20_HAT = r'$\widehat{\mathbfit{T}_\mathbf{2}}^{(0)}$'
B1_HAT = r'$\widehat{\mathbfit{B}_\mathbf{1}^\mathbf{+}}$'


def out_path(name, ext='png'):
    return os.path.join(output_dir, f'{name}_{taus_pd}.{ext}')


def load_nifti(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found: run run_in_vivo.py first')
    return np.asarray(read_nifti(path, export_all=False), dtype=float)


def method_dir(e, modality):
    return method_folder('in_vivo', taus_pd, IN_VIVO_DATASETS[e], modality, create=False)


# ---- maps and masks ---------------------------------------------------------------------------------------------
# final T2 maps (MAP estimation, map_estimation with reparametrize=True), (dataset, method, *hr)
t2 = np.array([[load_nifti(os.path.join(method_dir(e, m), 'T2_hat.nii.gz'))
                for m in METHODS] for e in experiments])
# initial T2 maps of the test dataset (dictionary-based initialization) and B1+ maps of T2-SPRING
t20_test = [load_nifti(os.path.join(method_dir(0, m), 'T20_hat.nii.gz')) for m in METHODS]
b1 = [load_nifti(os.path.join(method_dir(e, 't2spring'), 'B1_hat.nii.gz')) for e in experiments]
# test-retest SD of T2, saved by run_in_vivo.py
t2_std = np.array([tc.load(os.path.join(recon_root, f'stats_{m}.pt'), map_location='cpu', weights_only=True)
                   ['T2_hat_std'].numpy() for m in METHODS])

shape = t2.shape[2:]
load_mask = lambda key: coerce_mask_shape(load_nifti(require(invivo[key], f'invivo/{key}')), shape).astype(bool)
brain_mask = load_mask('brain_mask_bet')
tissues = {'WM': load_mask('wm_mask'), 'GM': load_mask('gm_mask')}

# rSD (Eq. 18): SD normalized by the mean T2 over all methods and both datasets (T2_ref)
t2_ref = np.nanmean(t2, axis=0).mean(axis=0)
rsd = 100. * np.divide(t2_std, t2_ref, out=np.full_like(t2_std, np.nan), where=np.isfinite(t2_ref) & (t2_ref > 0))

# ---- Figure 5: initial and final T2 maps of every method and B1+ map of T2-SPRING, test dataset --------------
groups = []
for i, m in enumerate(METHODS):
    columns = [(T20_HAT, t20_test[i], brain_mask, 't2'), (T2_HAT, t2[0, i], brain_mask, 't2')]
    if m == 't2spring':
        columns = [(B1_HAT, b1[0], brain_mask, 'b1')] + columns
    groups.append((METHOD_TITLES[m], columns))
plot_ortho_groups(
    groups, f'{T20_HAT}, {T2_HAT} and {B1_HAT} maps - test experiment',
    offset=offset, t2_clim=t2clim, t2_cmap=cmap_t2, b1_clim=b1clim, b1_cmap=cmap_b1, group_spacing_in=0.45,
    save_path=out_path('fig5_t20_t2_b1_maps') if save_mode else None, save_mode=save_mode, **FIG,
)

# ---- Figure 6: test and retest T2 maps and test-retest rSD ---------------------------------------------------
flip = lambda v: v[..., ::-1, :]                        # axis 1 of the volumes, as flip_axis1 in Figures 5 and 7
plot_test_retest(
    flip(t2[0][:, None]), flip(t2[1][:, None]), flip(rsd[:, None]), 0,
    rf'{T2_HAT} maps and rSD - test-retest experiments',
    flip(brain_mask),
    modality_titles=[METHOD_TITLES[m] for m in METHODS],
    clim=t2clim, cmap=cmap_t2, sd_clim=rsd_clim, sd_cmap='magma',
    cbar_label=r'$T_2$ [ms]', sd_cbar_label='rSD [%]', offset=offset,
    modalities_titles_fontsize=12, labels_fontsize=12, labeltext_fontsize=12,
    save_path=out_path('fig6_t2_test_retest'), save_mode=save_mode,
    gray_matter_mask=flip(tissues['GM']), white_matter_mask=flip(tissues['WM']),
)

# ---- goodness of fit, from <dataset>/<method>/gof.pt of run_in_vivo.py (Eqs. 22-24) ---------------------------
# each method over the echoes it fitted: all for T2-SRR and T2-SPRING, from the second for T2-SRR without echo 1
gof = {(m, e): tc.load(os.path.join(method_dir(e, m), 'gof.pt'), map_location='cpu',
                       weights_only=False) for m in METHODS for e in experiments}

# ---- Table 3 and the values quoted in Section 3.2 --------------------------------------------------------------
lines = [f'Table 3, tau_rho = {taus_pd:g}: median [Q1, Q3] within WM and GM; chi^2 (Eq. 23) over the fitted '
         f'echoes, mean of test and retest (test / retest)',
         f'{"Tissue":<7s}{"Method":<28s}{"T2 test [ms]":>24s}{"T2 retest [ms]":>24s}{"rSD [%]":>22s}{"chi^2":>24s}']
for t, mask in tissues.items():
    for i, m in enumerate(METHODS):
        chi2 = [gof[(m, e)]['chi2_tissue_median'][t].numpy().mean() for e in experiments]   # mean over the M images
        lines.append(f'{t:<7s}{METHOD_NAMES[m]:<28s}{fmt_quartiles(t2[0, i][mask]):>24s}'
                     f'{fmt_quartiles(t2[1, i][mask]):>24s}{fmt_quartiles(rsd[i][mask]):>22s}'
                     f'{f"{np.mean(chi2):.2f} ({chi2[0]:.2f} / {chi2[1]:.2f})":>24s}')
lines += ['', f'Mean of the test and retest T2 medians, deviation from the literature (WM {T2_REF["WM"]:g} ms, '
              f'GM {T2_REF["GM"]:g} ms) and test-retest difference of the medians']
for i, m in enumerate(METHODS):
    for t, mask in tissues.items():
        med = [np.nanmedian(t2[e, i][mask]) for e in range(len(experiments))]
        avg = np.mean(med)
        lines.append(f'{METHOD_NAMES[m]:<28s}{t:<4s}{avg:8.2f} ms ({100 * (avg - T2_REF[t]) / T2_REF[t]:+.1f}%)'
                     f'   |test - retest| {abs(med[0] - med[1]):.2f} ms')
lines += ['', 'B1+ of T2-SPRING: median [Q1, Q3] in WM and GM, 1st-99th percentiles within the brain mask']
for e, name in zip(experiments, ('test', 'retest')):
    p1, p99 = np.nanpercentile(b1[e][brain_mask], [1, 99])
    lines.append(f'{name:<8s}WM {fmt_quartiles(b1[e][tissues["WM"]], 3)}   GM {fmt_quartiles(b1[e][tissues["GM"]], 3)}'
                 f'   p1-p99 {p1:.3f} - {p99:.3f}')
txt = '\n'.join(lines)
print('\n' + txt + '\n')
with open(out_path('table3', 'txt'), 'w', encoding='utf-8') as fh:
    fh.write(txt + '\n')

# ---- Figure 7b (Eq. 24): chi^2_n within the LR masks of all images, averaged over test and retest -------------
profiles = {}
for t in tissues:
    profiles[t] = {}
    for m in METHODS:
        prof = np.mean([gof[(m, e)]['chi2_per_echo'][t].numpy() for e in experiments], axis=0)
        if m == 't2srr_no_te1':
            prof[0] = np.nan                       # echo 1 not fitted
        profiles[t][m] = prof
plot_chi2_per_echo(profiles, r'Goodness of fit per echo $\chi^2_n$ (in-vivo experiments)',
                   save_path=out_path('fig7b_chi2_per_echo') if save_mode else None)

def eta_from_headers():
    """Anisotropy factor eta: slice thickness of the test LR images / slice thickness of the HR template."""
    import nibabel as nib
    img_dir = require(invivo['test_images_dir'], 'invivo/test_images_dir')
    first = sorted(f for f in os.listdir(img_dir) if f.endswith(('.nii', '.nii.gz')))[0]
    lr_z = float(nib.load(os.path.join(img_dir, first)).header.get_zooms()[2])
    hr_z = float(nib.load(require(invivo['template'], 'invivo/template')).header.get_zooms()[2])
    return max(1, int(round(lr_z / hr_z)))


# ---- Figure 7a: chi^2 map of the reference (transverse) LR image, test dataset ---------------------------------
# shown on its own LR grid, each LR slice repeated eta times along the slice axis (no interpolation)
columns = []
for m in METHODS:
    g = gof[(m, 0)]
    # eta = number of HR slices per LR slice; gof.pt files written before the fix in run_in_vivo.py stored
    # hr_res / lr_res rounded (0) instead of eta: then eta is read from the voxel sizes in the NIfTI headers
    eta = int(g['eta']) if int(g['eta']) >= 1 else eta_from_headers()
    to_hr = lambda v, eta=eta: np.repeat(np.asarray(v), eta, axis=-1)
    columns.append((METHOD_TITLES[m], to_hr(g['chi2_map'][g['refimage']].numpy()),
                    to_hr(g['lr_brain_mask'][g['refimage']].numpy())))
plot_ortho_maps(
    columns, r'Goodness-of-fit map $\chi^2_{m_\mathrm{ref}}$ (in-vivo test experiment)',
    offset=offset, clim=chi2_clim,
    save_path=out_path('fig7a_chi2_map') if save_mode else None, **FIG,
)
