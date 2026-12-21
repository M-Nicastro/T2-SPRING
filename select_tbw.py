"""Selection of the time-bandwidth product TBW of the SLR pulses (Appendix A1, Table A1).

For each candidate TBW (2, 4, 6, 8 in the article), the T2-SPRING dictionary-based initialization (Section 2.1.4)
is run on the reference LR MS-MESE image of the in-vivo test dataset (first file of raw_images_dir), with the SEPG dictionary of that TBW and a
super-resolution operator whose through-plane slice profile D(eta) has the same TBW, so that the signal model and
the super-resolution model are consistent. The agreement between data and model is measured, in each voxel, by
the relative residual of the dictionary fit,

    || r_k - rho0_k u(R20_k, B1_k) ||_2 / || r_k ||_2        (r_k: normalized back-projection, Eq. 13),

and the TBW with the lowest mean residual within the WM u GM mask is selected. The script prints the selected
TBW and saves the table (mean and median residual in WM, GM and WM u GM) in
<figures_dir>/in_vivo/tbw_selection.txt. Use the selected value as tb in run_simulations.py and run_in_vivo.py,
and as --tb of normalize_image_range.py and run_motion_correction.py.

The selection is scale invariant (normalized dictionary matching, relative residual) and the reference image is
kept fixed by the registration, so it runs on the raw images, before normalize_image_range.py and
run_motion_correction.py (--images: another folder whose first file is the reference image).

The SEPG dictionaries of all candidates must exist in cache_dir (paths.json):
    python create_dictionary.py                # tb = 2, 4, 6, 8 (default)

In this script the time-bandwidth product is called tbw; in utils.py and the other scripts it is called tb.

Usage:
    python select_tbw.py                       # candidates 2 4 6 8, on GPU 0
    python select_tbw.py --tbw 2 4 --gpu 1     # selected candidates, on GPU 1
"""
import argparse
import os

import numpy as np
import torch as tc

from utils import (DEMO, get_paths, require, read_nifti, load_lr_dataset, head_mask_from_template,
                   clean_brain_mask, build_sr_operator, affine_to_motion_parameters, method_settings,
                   load_sepg_dictionary, dictionary_estimation, dictionary_path, figures_folder,
                   IN_VIVO_DATASETS)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--tbw', type=float, nargs='+', default=[2.] if DEMO else [2., 4., 6., 8.],
                    help='candidate time-bandwidth products (default: 2 4 6 8, as in Table A1)')
parser.add_argument('--images', default=None,
                    help='folder of the LR images, first file = reference image (default: raw_images_dir)')
parser.add_argument('--gpu', type=int, default=0, help='CUDA device')
parser.add_argument('--stat', choices=('mean', 'median'), default='mean',
                    help='statistic of the voxel-wise residual within WM u GM used for the selection (default: mean)')
parser.add_argument('--force', action='store_true',
                    help='recompute the initializations even if they are saved in the output folder')
args = parser.parse_args()

# ---- settings: must match run_in_vivo.py -------------------------------------------------------------------
device = f'cuda:{args.gpu}'
tc.cuda.set_device(args.gpu)
dtype = tc.float32
ftype = 'ls'                    # SLR filter design (least squares)
slice_thickness_ratio = 1.2     # refocusing / excitation slice thickness
refimage = 0                    # reference LR image: first file in the folder (the transverse image in our data)
deltaTE = tc.tensor([10.], dtype=dtype, device=device)   # echo spacing [ms]
modality = 't2spring'           # SEPG dictionary with B1+ estimation
tbw_list = sorted(set(float(t) for t in args.tbw))

# ---- input files (paths.json) ---------------------------------------------------------------------------------
paths = get_paths()
invivo = paths['invivo']
dataset = IN_VIVO_DATASETS[0]                                                     # test dataset
image_folder = require(args.images or invivo.get('raw_images_dir'), 'invivo/raw_images_dir')   # raw images
templatePath = require(invivo['template'], 'invivo/template')
brain_mask_path = require(invivo['brain_mask'], 'invivo/brain_mask')
wm_mask = read_nifti(require(invivo['wm_mask'], 'invivo/wm_mask'), export_all=False) > 0.5
gm_mask = read_nifti(require(invivo['gm_mask'], 'invivo/gm_mask'), export_all=False) > 0.5

# ---- data ------------------------------------------------------------------------------------------------------
(tilde_s, T_ri2r, T_r2w, T_si2w, T_s2r, lr_dim, lr_res, factor, hr_dim, hr_res, template,
 filenames) = load_lr_dataset(image_folder, refimage=refimage, templatePath=templatePath)
tilde_s = tc.tensor(tilde_s, dtype=dtype, device=device)
numEchoes = tilde_s.shape[1]
print(f'{len(filenames)} LR images in {image_folder}; reference image: {filenames[refimage]}')

headmask = tc.tensor(head_mask_from_template(template), dtype=tc.bool, device=device)   # matching mask
brain_mask = tc.tensor(clean_brain_mask(read_nifti(brain_mask_path, export_all=False).copy()),
                       dtype=tc.bool, device=device)                                    # smooth-field fit mask

# motion parameters phi_m from the headers; only the reference image is used
cay_init, trans_init = affine_to_motion_parameters(T_ri2r)
affine_init = tc.tensor(np.stack((cay_init, trans_init)), dtype=dtype, device=device)
affine_ref = affine_init[:, refimage:refimage + 1, :]

# ---- dictionaries of all candidates ----------------------------------------------------------------------------
missing = [t for t in tbw_list
           if not os.path.isfile(dictionary_path(numEchoes, t, slice_thickness_ratio=slice_thickness_ratio, ftype=ftype))]
if missing:
    raise FileNotFoundError('SEPG dictionary missing for tbw = ' + ', '.join(f'{t:g}' for t in missing)
                            + ': run ' + '; '.join(f'python create_dictionary.py --tbw {t:g}' for t in missing))
_, _, B1_values, _, _ = load_sepg_dictionary(device, ftype=ftype, numEchoes=numEchoes, tb=tbw_list[0],
                                             slice_thickness_ratio=slice_thickness_ratio)


def operator_builder(tbw):
    """Super-resolution operator A_mref of the reference image with the slice profile of this TBW."""
    opx, opxT, _, _, _, _, _ = build_sr_operator(
        numEchoes, affine_ref, 1, hr_dim, lr_dim, device, dtype=dtype, discard_first_TE=False, lr_mask=None, tb=tbw)
    return opx, opxT


# ---- dictionary-based initialization for each candidate and fit residual -------------------------------------
sepg, discard_first_TE, estimateB1 = method_settings(modality)
out_folder = os.path.join(paths['results_dir'], 'in_vivo', 'tbw_selection', dataset)
os.makedirs(out_folder, exist_ok=True)
opx0, opxT0 = operator_builder(tbw_list[0])
*_, report = dictionary_estimation(
    tilde_s[refimage:refimage + 1], opxT0, deltaTE, ftype=ftype, opx=opx0, nonzeromask=headmask,
    augmentation_mask=brain_mask, sepg=sepg, estimateB1=estimateB1, B1_values=B1_values, T_r2w=T_r2w,
    tb=list(tbw_list), map_to_hr=True, discard_first_TE=discard_first_TE, dtype=dtype, savefolder=out_folder,
    slice_thickness_ratio=slice_thickness_ratio, force_recon=args.force, apply_smoothing=True,
    field_kwargs=dict(fit_mask=brain_mask, erode=0, n_fit_max=10**9), show_distribution=False,
    wm_mask=wm_mask, gm_mask=gm_mask, operator_builder=operator_builder, tb_select_stat=args.stat,
)

# ---- summary ---------------------------------------------------------------------------------------------------
per_tbw, best_tbw, region = report['per_tb'], report['best_tb'], report['selected_on']
regions = [r for r in ('WM', 'GM', 'WM+GM') if r in per_tbw[best_tbw]]
lines = ['Selection of the time-bandwidth product TBW of the SLR pulses (Appendix A1, Table A1)',
         f'{dataset} dataset, reference image {filenames[refimage]}; T2-SPRING dictionary-based initialization',
         f'voxel-wise relative residual of the dictionary fit [%], mean / median; '
         f'selection: lowest {args.stat} in {region.replace("+", " u ")}',
         '',
         '  TBW' + ''.join(f'{r.replace("+", " u "):>22s}' for r in regions)]
for t in tbw_list:
    lines.append(f'{t:5g}' + ''.join(f'{100 * per_tbw[t][r]["mean"]:12.2f} /{100 * per_tbw[t][r]["median"]:7.2f}'
                                     for r in regions) + ('   <- selected' if t == best_tbw else ''))
lines += ['', f'selected TBW = {best_tbw:g}']
summary = '\n'.join(lines)
print('\n' + summary)

out_txt = os.path.join(figures_folder('in_vivo'), 'tbw_selection.txt')
with open(out_txt, 'w') as fh:
    fh.write(summary + '\n')
print(f'saved: {out_txt}')
