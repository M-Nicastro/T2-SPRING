"""Figures and tables of the Monte Carlo simulations (Section 3.1).

Reads the results of run_simulations.py (run with --analyze_res) from <results_dir>/simulations/tau_<tau> and the
ground truth from <gt_dir>, and writes to <figures_dir>/simulations:
  - fig2_t2_b1_maps_<tau>.png / .txt         Figure 2 and Table 1: T2 maps of one realization for every method,
                                              B1+ map of T2-SPRING and ground truth; median [Q1, Q3] in WM and GM
                                              (and the 1st-99th percentiles of B1+ quoted in Section 3.1);
  - fig3_t2_mc_metrics_<tau>.png / .txt      Figure 3 and Table 2: rSD, rBIAS and rRMSE of T2 (Eqs. 18-20);
  - table2_chi2_<tau>.txt                    Table 2: goodness of fit chi^2 (Eq. 23);
  - fig4a_chi2_maps_<tau>.png                Figure 4a: chi^2 map of the reference LR image (Eq. 22);
  - fig4b_chi2_per_echo_<tau>.png            Figure 4b: chi^2_n per echo in WM and GM (Eq. 24);
  - figA2e_b1_global_min_smooth_<tau>.png    Figure A2e: B1+ from the voxel-wise global minimum and from the
                                              smooth field (needs save_global_min_b1 = True in run_simulations.py).
No GPU is needed.

Usage:
    python analyze_simulations.py                  # tau_rho = 1e-2, as in the article
    python analyze_simulations.py --taus_pd 0.1
"""
import argparse
import os

import numpy as np
import torch as tc
import cmcrameri.cm as cmc

from utils import (METHODS, METHOD_NAMES, METHOD_TITLES, display_brain_mask, load_navia_colormap, read_nifti,
                   load_simulation_gt, plot_monte_carlo_metrics, plot_ortho_groups, plot_ortho_maps, plot_chi2_per_echo,
                   results_folder, method_folder, figures_folder)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--taus_pd', type=float, default=1e-2, help='tau_rho of the reconstructions to analyze')
args = parser.parse_args()

# ---- settings -----------------------------------------------------------------------------------------------
taus_pd = args.taus_pd
save_mode = True                # save the figures (False: show them)
mc_folder = results_folder('simulations', taus_pd, create=False)
output_maps_dir = figures_folder('simulations')

offset = (0, -20, 10)           # slice offsets of the axial, coronal and sagittal views

# color maps: log-processed Navia for T2 (Fuderer et al., 2025), cyclic vikO for B1+ (Crameri, 2018)
t2clim = (40., 140.)
cmap_t2 = load_navia_colormap(apply_log=True, lo_lev=t2clim[0], up_lev=t2clim[1], name='log_navia_T2')
b1clim = (0.7, 1.2)
cmap_b1 = cmc.vikO
clim_by_metric = ((0., 2.0), (-50., 50.), (0, 50.))   # rSD, rBIAS, rRMSE [%] (Figure 3)
chi2_clim = (0.64, 6.25)                               # Figure 4a

# notation of the article: maps in bold italic (\bm{T_2}, \widehat{\bm{B_1^+}}), scalars T_2, B_1^+
T2_HAT, T2_GT = r'$\widehat{\mathbfit{T}_\mathbf{2}}$', r'$\mathbfit{T}_\mathbf{2}$'
B1_HAT, B1_GT = r'$\widehat{\mathbfit{B}_\mathbf{1}^{\mathbf{+}}}$', r'$\mathbfit{B}_\mathbf{1}^{\mathbf{+}}$'


def out_path(name):
    return os.path.join(output_maps_dir, f'{name}_{taus_pd}.png') if save_mode else None


# ---- Monte Carlo results: T2 statistics of every method, maps of one realization ----------------------------
t2_std, t2_bias, t2_rmse, t2_hat = [], [], [], []
for modality in METHODS:
    stats = tc.load(os.path.join(mc_folder, f'stats_{modality}.pt'), map_location='cpu', weights_only=True)
    recon = tc.load(os.path.join(mc_folder, f'last_realization_{modality}.pt'), map_location='cpu', weights_only=True)
    t2_std.append(stats['T2_hat_std'].numpy())
    t2_bias.append(stats['T2_hat_bias'].numpy())
    t2_rmse.append(stats['T2_hat_rmse'].numpy())
    t2_hat.append(recon['T2_hat'].numpy())
    if modality == 't2spring':
        b1_hat = recon['B1_hat'].numpy()          # B1+ is estimated only by T2-SPRING
hr_shape = t2_hat[0].shape

# ---- ground truth, saved by run_simulations.py ----------------------------------------------------------------
gt = load_simulation_gt(hr_shape)
gt_t2, gt_b1 = gt['T2'], gt['B1']
wm_mask = gt['masks'][0].astype(bool)
gm_mask = gt['masks'][1].astype(bool)
brain_mask = display_brain_mask(gt['masks'][3])      # cleaned (largest component, holes filled, eroded) for display

# ---- Figure 2 and Table 1: T2 maps of every method, B1+ map of T2-SPRING and ground truth (one realization) --
t2_b1_groups = [(METHOD_TITLES[m], [(T2_HAT, t2_hat[i], brain_mask, 't2')]) for i, m in enumerate(METHODS)]
t2_b1_groups[-1][1].append((B1_HAT, b1_hat, brain_mask, 'b1'))
t2_b1_groups.append(('GT', [(T2_GT, gt_t2, brain_mask, 't2'), (B1_GT, gt_b1, brain_mask, 'b1')]))
plot_ortho_groups(
    t2_b1_groups,
    rf'Single Monte Carlo realization: {T2_HAT}, {B1_HAT} and GT maps',
    offset=offset, t2_clim=t2clim, t2_cmap=cmap_t2, b1_clim=b1clim, b1_cmap=cmap_b1,
    save_path=out_path('fig2_t2_b1_maps'), save_mode=save_mode, wm_mask=wm_mask, gm_mask=gm_mask,
)

# ---- Figure 3 and Table 2: rSD, rBIAS and rRMSE of T2, normalized by the ground-truth T2 ---------------------
plot_monte_carlo_metrics(
    np.stack(t2_std)[:, None], np.stack(t2_bias)[:, None], np.stack(t2_rmse)[:, None], 0,
    rf' {T2_HAT} Monte Carlo metrics',
    brain_mask,
    clim_by_metric=clim_by_metric,
    show_mean=True,
    mask_metric='median',
    scaling=gt_t2[None] * 1e-2,
    cbar_label=r'REL. ERROR [%]',
    offset=offset,
    white_matter_mask=wm_mask,
    gray_matter_mask=gm_mask,
    save_path=out_path('fig3_t2_mc_metrics'),
    save_mode=save_mode,
    save_as_table=save_mode,
    symmetric_bias_colormap=True,
    modality_titles=[METHOD_TITLES[m] for m in METHODS],
)

# ---- Figure A2e: B1+ from the voxel-wise global minimum and from the smooth field (T2-SPRING), realization 0 --
b1_smooth_path = os.path.join(method_folder('simulations', taus_pd, 'realization_0', 't2spring', create=False), 'B1_hat.nii.gz')
b1_global_min_path = os.path.join(os.path.dirname(b1_smooth_path), 'global_min', 'B1_hat.nii.gz')
if os.path.exists(b1_global_min_path) and os.path.exists(b1_smooth_path):
    plot_ortho_groups(
        [('Global minimum', [(B1_HAT, read_nifti(b1_global_min_path, export_all=False), brain_mask, 'b1')]),
         ('Smooth field', [(B1_HAT, read_nifti(b1_smooth_path, export_all=False), brain_mask, 'b1')])],
        rf'{B1_HAT} maps: simulation',
        offset=offset, b1_clim=b1clim, b1_cmap=cmap_b1,
        save_path=out_path('figA2e_b1_global_min_smooth'), save_mode=save_mode,
    )
else:
    print(f'Skipping Figure A2e: {b1_global_min_path} or {b1_smooth_path} not found '
          f'(run the simulations with save_global_min_b1 = True)')

# ---- goodness of fit (Table 2, Figure 4; Eqs. 22-24), from gof_<method>.pt of run_simulations.py ---------------
# each method over the echoes it fitted: all for T2-SRR and T2-SPRING, from the second for T2-SRR without echo 1
gof = {m: tc.load(os.path.join(mc_folder, f'gof_{m}.pt'), map_location='cpu', weights_only=False)
       for m in METHODS}
tissues = ('WM', 'GM')

# Table 2 (Eq. 23): chi^2 = 1/(J M) sum_j sum_m median_{l in Omega_m} chi^2(j)_{m,l}
lines = [f'Goodness of fit chi^2 (Eq. 23), tau_rho = {taus_pd:g}, over the fitted echoes',
         f'{"Method":<28s}{"echoes":>8s}' + ''.join(f'{t:>10s}' for t in tissues)]
for m in METHODS:
    cells = [gof[m]['chi2_tissue_median'][t].numpy().mean() for t in tissues]
    lines.append(f'{METHOD_NAMES[m]:<28s}{gof[m]["fitted_echoes"]:>8s}' + ''.join(f'{c:>10.2f}' for c in cells))
txt = '\n'.join(lines)
print('\n' + txt + '\n')
with open(os.path.join(output_maps_dir, f'table2_chi2_{taus_pd}.txt'), 'w', encoding='utf-8') as fh:
    fh.write(txt + '\n')

# Figure 4b (Eq. 24): chi^2_n within the LR masks of all images, averaged over the realizations
profiles = {}
for t in tissues:
    profiles[t] = {}
    for m in METHODS:
        prof = gof[m]['chi2_per_echo'][t].numpy().mean(axis=0)
        if m == 't2srr_no_te1':
            prof[0] = np.nan                       # echo 1 not fitted
        profiles[t][m] = prof
plot_chi2_per_echo(profiles, r'Goodness of fit per echo $\chi^2_n$ (Monte Carlo experiments)',
                   save_path=out_path('fig4b_chi2_per_echo'))

# Figure 4a: chi^2 map of the reference LR image (psi_y = 0) averaged over the realizations. Its LR grid is the HR
# grid downsampled by eta along the slice axis (last axis): each LR slice is repeated eta times to show it on the
# HR grid (no interpolation), so that the coronal and sagittal rows show the 4-mm slices.
eta = hr_shape[2] // gof[METHODS[0]]['chi2_map'].shape[-1]
to_hr = lambda v: np.repeat(np.asarray(v), eta, axis=-1)[..., :hr_shape[2]]
plot_ortho_maps(
    [(METHOD_TITLES[m], to_hr(gof[m]['chi2_map'][gof[m]['refimage']].numpy()), brain_mask) for m in METHODS],
    r'Goodness-of-fit map $\chi^2_{m_\mathrm{ref}}$ (Monte Carlo experiments)',
    offset=offset,
    clim=chi2_clim,
    save_path=out_path('fig4a_chi2_maps'),
)
