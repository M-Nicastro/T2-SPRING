"""Selection of the regularization parameter tau_rho (called tau_pd in the code; Appendix A4, Table A2).

Reads the Monte Carlo reconstructions of run_simulations.py for every tau_rho of the grid and compares the
estimated T2 map of each method with the ground truth through the structural similarity index (SSIM;
Wang et al., 2004), as in the article:

  - SSIM computed voxel-wise in 3D (scikit-image structural_similarity) with a Gaussian window with a standard
    deviation of 1.5 voxels, after clipping both T2 maps to [0, 200] ms, so that the long T2 of CSF does not
    dominate the dynamic range, and setting them to zero outside the brain mask;
  - SSIM maps averaged over the realizations and summarized by their median within the brain mask;
  - for each method, the tau_rho with the highest median SSIM is selected.

Only realizations available for every tau_rho of a method are used, so that all values are compared on the
same noise realizations. A summary is saved as a text file in <figures_dir>/simulations (paths.json).

Usage:
    python select_tau.py --exp_nums 0-9                 # as in the article (10 realizations)
    python select_tau.py --exp_nums 10                  # single realization
"""
import argparse
import os

import numpy as np
from skimage.metrics import structural_similarity

from utils import (DEMO, parse_realizations, read_nifti, load_simulation_gt, simulation_gt_path, method_folder,
                   figures_folder, get_paths, METHOD_NAMES)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--exp_nums', type=str, nargs='+', default=['0-1'] if DEMO else ['0-9'],
                    help='Monte Carlo realizations to use: ranges and/or numbers, e.g. 10-50 or 0-9 12 '
                         '(range ends included); realizations not found for every tau are skipped')
parser.add_argument('--out_dir', default=None,
                    help='folder where the summary .txt file is saved (default: <figures_dir>/simulations)')
args = parser.parse_args()
args.exp_nums = parse_realizations(args.exp_nums)
if args.out_dir is None:
    args.out_dir = figures_folder('simulations')

# ---- settings: must match run_simulations.py ---------------------------------------------------------------
taus_list = sorted([1e-4, 1e-3, 1e-2, 1e-1, 1])   # tau_rho grid
if DEMO:                                           # test.py: the values run by run_simulations.py in demo mode
    taus_list = [1e-2, 1e-1]

modalities = METHOD_NAMES
reparametrize = True              # the reconstructions were run with reparametrize=True (the default)

# ---- SSIM settings (Appendix A4) ----------------------------------------------------------------------------
T2_RANGE = (0., 200.)             # [ms] both maps are clipped to this range; data range L = 200 ms
SSIM_SIGMA = 1.5                  # standard deviation of the Gaussian window [voxels]


def map_path(taus_pd, exp_num, modality, map_name='T2'):
    """MAP map of one realization and method, as saved by run_simulations.py."""
    folder = method_folder('simulations', taus_pd, f'realization_{exp_num}', modality, create=False)
    return os.path.join(folder, f'{map_name}_hat{"" if reparametrize else "_no_reparam"}.nii.gz')


def prepare(t2, brain):
    """T2 map clipped to T2_RANGE and set to the lower bound (0) outside the brain mask."""
    lo, hi = T2_RANGE
    t2 = np.clip(np.nan_to_num(np.asarray(t2, dtype=float), nan=lo, posinf=hi, neginf=lo), lo, hi)
    return np.where(brain, t2, lo)


def ssim_map(t2_hat, t2_gt):
    """Voxel-wise 3D SSIM map (Gaussian window, sigma = SSIM_SIGMA voxels, data range = width of T2_RANGE)."""
    _, smap = structural_similarity(t2_hat, t2_gt, data_range=T2_RANGE[1] - T2_RANGE[0], full=True,
                                    gaussian_weights=True, sigma=SSIM_SIGMA, use_sample_covariance=False)
    return smap


# ground-truth T2 map and brain mask, saved by run_simulations.py (masks: WM, GM, head, brain, GM + WM, CSF)
gt = load_simulation_gt()
brain = gt['masks'][3].astype(bool)
t2_gt = prepare(gt['T2'], brain)

print(f'Monte Carlo folders: {get_paths()["results_dir"]}/simulations/tau_<tau>')
print(f'Requested realizations: {args.exp_nums[0]}..{args.exp_nums[-1]} ({len(args.exp_nums)})')

header = f'{"Method":28s}{"tau_pd":>9s}{"n_exp":>7s}{"median SSIM":>14s}'
print('\nMedian SSIM of the T2 maps within the brain mask (SSIM maps averaged over the realizations)')
print(header)
full_lines = ['', 'Median SSIM of the T2 maps within the brain mask (SSIM maps averaged over the realizations)',
              header, '-' * len(header)]

summary = {}
for modality, name in modalities.items():
    # realizations available for every tau_rho of this method
    exps = [e for e in args.exp_nums if all(os.path.exists(map_path(t, e, modality)) for t in taus_list)]
    missing = sorted(set(args.exp_nums) - set(exps))
    if missing:
        msg = f'{name:28s}  note: realizations {missing} skipped (not available for every tau_pd)'
        print(msg)
        full_lines.append(msg)
    if not exps:
        msg = f'{name:28s}  -> no complete set of results found'
        print(msg)
        full_lines.append(msg)
        continue

    scores = []
    for taus_pd in taus_list:
        ssim_sum = np.zeros_like(t2_gt)
        for exp_num in exps:
            path = map_path(taus_pd, exp_num, modality)
            t2_hat = np.asarray(read_nifti(path, export_all=False), dtype=float)
            if t2_hat.shape != t2_gt.shape:
                raise ValueError(f'T2 map shape {t2_hat.shape} does not match GT shape {t2_gt.shape}: {path}')
            ssim_sum += ssim_map(prepare(t2_hat, brain), t2_gt)
        median_ssim = float(np.median((ssim_sum / len(exps))[brain]))
        scores.append(median_ssim)
        row = f'{name:28s}{taus_pd:9g}{len(exps):7d}{median_ssim:14.4f}'
        print(row)
        full_lines.append(row)

    best = int(np.argmax(scores))
    summary[name] = (taus_list[best], len(exps), scores[best])
    edge = ' (edge of the grid: extend the range)' if best in (0, len(taus_list) - 1) else ''
    opt = f'{"":28s}-> optimal tau_pd (maximum median SSIM): {taus_list[best]:g}{edge}'
    print(opt + '\n')
    full_lines += [opt, '']

summary_lines = [
    'Summary: optimal tau_pd (maximum median SSIM of the T2 maps within the brain mask)',
    f'Monte Carlo folders: {get_paths()["results_dir"]}/simulations/tau_<tau>',
    f'Requested realizations: {args.exp_nums[0]}..{args.exp_nums[-1]} ({len(args.exp_nums)})',
    f'tau_pd grid: {", ".join(f"{t:g}" for t in taus_list)}',
    '',
    f'  {"Method":28s}{"tau_pd":>9s}{"n_exp":>7s}{"median SSIM":>14s}',
]
for name, (taus_pd, n_exp, score) in summary.items():
    summary_lines.append(f'  {name:28s}{taus_pd:9g}{n_exp:7d}{score:14.4f}')

print('\n'.join(summary_lines))

os.makedirs(args.out_dir, exist_ok=True)
out_path = os.path.join(args.out_dir,
                        f'tau_selection_SSIM_realizations{args.exp_nums[0]}-{args.exp_nums[-1]}.txt')
settings_lines = [
    '',
    'Settings',
    f'  realizations used: {", ".join(str(e) for e in args.exp_nums)}',
    f'  T2 clipped to [{T2_RANGE[0]:g}, {T2_RANGE[1]:g}] ms, set to {T2_RANGE[0]:g} outside the brain mask',
    f'  Gaussian window sigma = {SSIM_SIGMA:g} voxels, data range = {T2_RANGE[1] - T2_RANGE[0]:g} ms',
    f'  reparametrize = {reparametrize}',
    f'  GT: {simulation_gt_path()}',
    f'  brain-mask voxels: {int(brain.sum())}',
]
with open(out_path, 'w') as f:
    f.write('\n'.join(summary_lines + ['', 'Full results (every tau_pd)'] + full_lines + settings_lines) + '\n')
print(f'\nSummary, full table and settings saved to {out_path}')
