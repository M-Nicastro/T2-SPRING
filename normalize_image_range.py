"""Intensity normalization of the in-vivo LR MS-MESE images and noise estimation (Appendix A5.2-A5.3).

All LR MS-MESE images (test and retest, one 4D NIfTI file per slice orientation, echoes along the last axis) are
divided by a single common scaling factor: the median first-echo signal of the reference LR image (the first file
in sorted order; the transverse image of the test dataset in the article) within its LR WM mask. The LR masks are
the HR masks (on the grid of the template) projected onto each LR image with the scanner geometry of the headers
(operator A_m with phi_m = 0, Eq. 1) and binarized at 0.5. The normalized images are written with the same file
names and headers to the output folder; all later steps (run_motion_correction.py, run_in_vivo.py) run on them.

Noise estimation (--mppca, default): the noise standard deviation of each normalized image is estimated with
Marchenko-Pastur PCA (MP-PCA; DIPy, dipy.denoise.localpca.mppca) from its multi-echo magnitude images; the voxel-wise
noise map is averaged within the LR brain mask. By default (--sigma-reference-only) only the reference image is used;
with --no-sigma-reference-only the noise maps of all images are averaged (the article, Appendix A5.3), giving a single
sigma. MP-PCA is only computed on the patches that cover the brain, and, with
--no-sigma-reference-only, the images are processed in parallel (--jobs). The SNR of each image
is its median first-echo signal within its LR WM mask divided by sigma. --no-mppca: no estimation; a value can be
given with --sigma.

The scaling factor, sigma and the SNR are saved in <output>/normalization.json, from which run_motion_correction.py
and run_in_vivo.py read sigma (unless it is set there explicitly).

Usage:
    python normalize_image_range.py                  # folders and masks from paths.json, sigma with MP-PCA
    python normalize_image_range.py --no-mppca --sigma 0.0278
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import torch as tc

from utils import (get_paths, require, read_nifti, load_lr_dataset, build_sr_operator, affine_to_motion_parameters,
                   project_mask, NORMALIZATION_FILE)


def parse_args():
    invivo = get_paths()['invivo']           # defaults from paths.json
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images', default=invivo.get('raw_images_dir'),
                   help='folder with all LR MS-MESE images, not normalized (paths.json: raw_images_dir)')
    p.add_argument('--output', default=invivo.get('normalized_images_dir'),
                   help='output folder of the normalized images (paths.json: normalized_images_dir)')
    p.add_argument('--template', default=invivo.get('template'), help='HR template (defines the HR grid)')
    p.add_argument('--wm-mask', default=invivo.get('wm_mask'), help='HR WM mask (normalization and SNR)')
    p.add_argument('--brain-mask', default=invivo.get('brain_mask'), help='HR brain mask (average of the noise maps)')
    p.add_argument('--tb', type=float, default=2.0,
                   help='time-bandwidth product of the slice profile of the projection operator (as in run_in_vivo.py)')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--mppca', action=argparse.BooleanOptionalAction, default=True,
                   help='estimate sigma with MP-PCA (DIPy) on the normalized images (default); --no-mppca: skip it')
    p.add_argument('--sigma-reference-only', action=argparse.BooleanOptionalAction, default=True,
                   help='MP-PCA on the reference image only (default, faster); --no-sigma-reference-only: on all images, '
                        'sigma averaged over them (as in the article)')
    p.add_argument('--jobs', type=int, default=None,
                   help='with --no-sigma-reference-only: images processed in parallel by MP-PCA (default: number of CPU cores, '
                        'at most the number of images)')
    p.add_argument('--patch-radius', type=int, default=2,
                   help='MP-PCA patch radius in voxels (DIPy default 2: 5x5x5 patches)')
    p.add_argument('--sigma', type=float, default=None,
                   help='noise standard deviation of the normalized images, saved instead of the MP-PCA estimate')
    return p.parse_args()


def mppca_sigma_in_mask(data, brain, patch_radius):
    """Mean MP-PCA noise sigma within the brain mask of one image (data: (*lr, echoes), normalized).

    Only the patches that cover brain voxels are computed: the volume is cropped to the bounding box of the brain mask
    dilated by the patch radius, and DIPy runs only on patches centered in this dilated mask. The sigma of every brain
    voxel is then the same as with the whole field of view (all patches that contain it are computed), at a
    fraction of the cost."""
    from dipy.denoise.localpca import mppca
    from scipy.ndimage import binary_dilation
    t0 = time.time()
    r = int(patch_radius)
    support = binary_dilation(brain, structure=np.ones((3, 3, 3), bool), iterations=r)
    idx = np.nonzero(support)
    lo = [max(0, int(i.min()) - r) for i in idx]
    hi = [min(n, int(i.max()) + r + 1) for i, n in zip(idx, brain.shape)]
    box = tuple(slice(l, h) for l, h in zip(lo, hi))
    with np.errstate(invalid='ignore', divide='ignore'):      # 0/0 outside the mask (voxels in no patch): unused
        _, sigma_map = mppca(data[box], mask=support[box], patch_radius=r, return_sigma=True)
    return float(np.mean(sigma_map[brain[box]])), time.time() - t0


def run(args):
    images_dir = require(args.images, 'invivo/raw_images_dir')
    if not args.output:
        raise ValueError('no output folder: set normalized_images_dir in paths.json or use --output')
    if os.path.abspath(args.output) == os.path.abspath(images_dir):
        raise ValueError('the output folder must differ from the input folder (the input images are not overwritten)')
    os.makedirs(args.output, exist_ok=True)
    device, dtype = tc.device(args.device), tc.float32

    # ---- LR images and scanner geometry --------------------------------------------------------------------------
    (lr_images, T_ri2r, T_r2w, T_si2w, T_s2r, lr_dim, lr_res, factor, hr_dim, hr_res, template,
     filenames) = load_lr_dataset(images_dir, templatePath=require(args.template, 'invivo/template'))
    nstack = lr_images.shape[0]
    print(f'{nstack} LR images in {images_dir}; reference image: {filenames[0]}', flush=True)

    # ---- LR masks: HR masks projected with the header geometry (phi_m = 0), threshold 0.5 -------------------------
    cays, trans = affine_to_motion_parameters(T_ri2r)
    affine = tc.as_tensor(np.stack((cays, trans)), dtype=dtype, device=device)
    opx, _, _, _, _, _, _ = build_sr_operator(1, affine, nstack, hr_dim, lr_dim, str(device), tb=args.tb, dtype=dtype)

    def lr_masks(path, key):
        hr = read_nifti(require(path, key), export_all=False) > 0.5
        if tuple(hr.shape) != tuple(hr_dim):
            raise ValueError(f'{key}: HR mask shape {tuple(hr.shape)} != HR grid {tuple(hr_dim)}')
        with tc.no_grad():
            return project_mask(hr, opx, nstack, 1, device).cpu().numpy()          # (nstack, *lr) bool

    wm_lr = lr_masks(args.wm_mask, 'invivo/wm_mask')
    if wm_lr[0].sum() == 0:
        raise ValueError('the LR WM mask of the reference image is empty')

    # ---- common scaling factor ---------------------------------------------------------------------------------
    first_echo = lr_images[:, 0]                                                    # (nstack, *lr)
    scale = float(np.median(first_echo[0][wm_lr[0]]))
    print(f'scaling factor: median first-echo signal of the reference image in its LR WM mask = {scale:.6g} '
          f'({int(wm_lr[0].sum())} voxels)', flush=True)

    # ---- normalized images: same file names and headers ----------------------------------------------------------
    for name in filenames:
        img = nib.load(os.path.join(images_dir, name))
        header = img.header.copy()
        header.set_data_dtype(np.float32)
        header.set_slope_inter(1, 0)
        data = (np.asarray(img.dataobj, dtype=np.float64) / scale).astype(np.float32)
        nib.save(nib.Nifti1Image(data, img.affine, header), os.path.join(args.output, name))
    print(f'normalized images written to {args.output}', flush=True)

    # ---- noise level -------------------------------------------------------------------------------------------
    sigma, sigma_per_image, snr_per_image = args.sigma, None, None
    if args.mppca and args.sigma is None:
        brain_lr = lr_masks(args.brain_mask, 'invivo/brain_mask')
        used = [0] if args.sigma_reference_only else list(range(nstack))
        jobs = max(1, min(args.jobs or os.cpu_count() or 1, len(used)))
        print(f'MP-PCA (DIPy) on {len(used)} image(s)' + (f', {jobs} in parallel' if jobs > 1 else '')
              + ', within the brain (bounding box and mask dilated by the patch radius)', flush=True)
        tasks = {a: (np.moveaxis(lr_images[a], 0, -1) / scale, brain_lr[a], args.patch_radius) for a in used}
        sigma_per_image = [None] * nstack

        def report(a, result):
            sigma_per_image[a], seconds = result
            print(f'  MP-PCA {filenames[a]}: mean sigma in the LR brain mask = {sigma_per_image[a]:.5g} '
                  f'({seconds:.0f} s)', flush=True)

        if jobs == 1:                                   # one image (default) or --jobs 1: no worker processes
            for a, task in tasks.items():
                report(a, mppca_sigma_in_mask(*task))
        else:                                           # all images: one worker process per image
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                futures = {pool.submit(mppca_sigma_in_mask, *task): a for a, task in tasks.items()}
                for fut in as_completed(futures):
                    report(futures[fut], fut.result())
        sigma = float(np.mean([sigma_per_image[a] for a in used]))
    if sigma is not None:
        snr_per_image = [float(np.median(first_echo[a][wm_lr[a]]) / scale / sigma) for a in range(nstack)]
        print(f'sigma = {sigma:.5g} (normalized images); SNR (first echo, WM) = {np.mean(snr_per_image):.1f}',
              flush=True)
    else:
        print('sigma not estimated (--no-mppca without --sigma): set it in run_motion_correction.py (--sigma) '
              'and run_in_vivo.py (std_noise)', flush=True)

    summary = {
        'scaling_factor': scale,
        'reference_image': filenames[0],
        'files': list(filenames),
        'sigma': sigma,
        'sigma_method': (('MP-PCA (DIPy), mean within the LR brain mask of the reference image'
                          if args.sigma_reference_only else
                          'MP-PCA (DIPy), mean within the LR brain masks over all images')
                         if sigma_per_image is not None else ('given (--sigma)' if sigma is not None else None)),
        'sigma_per_image': sigma_per_image,
        'snr': float(np.mean(snr_per_image)) if snr_per_image is not None else None,
        'snr_per_image': snr_per_image,
        'mppca_patch_radius': args.patch_radius if sigma_per_image is not None else None,
        'tb': args.tb,
        'input_dir': os.path.abspath(images_dir),
        'wm_mask': os.path.abspath(args.wm_mask),
        'brain_mask': os.path.abspath(args.brain_mask) if args.brain_mask else None,
    }
    with open(os.path.join(args.output, NORMALIZATION_FILE), 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(f'saved: {os.path.join(args.output, NORMALIZATION_FILE)}')


if __name__ == '__main__':
    run(parse_args())
