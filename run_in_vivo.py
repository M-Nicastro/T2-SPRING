"""In-vivo reconstructions (Section 2.2.3.2).

Reconstructs the test and retest datasets (four LR MS-MESE images each, intensity-normalized with
normalize_image_range.py and registered with run_motion_correction.py, Appendix A5; sigma from normalization.json)
with T2-SPRING, T2-SRR without the first echo and T2-SRR: dictionary-based initialization (Section 2.1.4) from
the transverse reference image, then MAP estimation (Eq. 12). Input files are set in paths.json. Results are saved in <results_dir>/in_vivo/tau_<tau>/<dataset>/<method>/
(dataset: test, retest; method: t2srr, t2srr_no_te1, t2spring) and reloaded if they exist; the test-retest
statistics in <results_dir>/in_vivo/tau_<tau>/. Also computes the goodness of fit (Eqs. 21-24) used by
analyze_in_vivo.py.

The time-bandwidth product tb of the SLR pulses is set below (2 in the article); it is selected with
select_tbw.py (Appendix A1, Table A1).
"""
from utils import (head_mask_from_template, estimate_tau_r2, load_sepg_dictionary,
                   method_settings, dictionary_estimation, map_estimation, echo_train_model,
                   load_lr_dataset, build_sr_operator, build_regularizers, clean_brain_mask,
                   goodness_of_fit, project_mask, affine_to_motion_parameters, read_nifti, get_paths, require,
                   results_folder, method_folder, welford_update, read_sigma, IN_VIVO_DATASETS, DEMO)
import torch as tc
import os
import numpy as np

# ---- device ----------------------------------------------------------------------------------------------
device_number = 0               # CUDA device
device = f'cuda:{device_number}'
dtype = tc.float32

# ---- model and MAP estimation ------------------------------------------------------------------------------
noiseDist = 'Rician'
nitr = 20                       # maximum number of L-BFGS iterations
lr = 1.0                        # L-BFGS step size
regType = 'TV'
tb = 2.                         # time-bandwidth product of the SLR pulses (Table A1)
taus_pd_list  = [1e-2,]         # tau_rho, selected on the simulations (Appendix A4)
if DEMO:                        # test.py: two L-BFGS iterations
    nitr = 2
slice_thickness_ratio = 1.2     # refocusing / excitation slice thickness
ftype = 'ls'                    # SLR filter design (least squares)

# ---- saving and loading ------------------------------------------------------------------------------------
force_dictionary = False        # True: recompute the dictionary-based initializations instead of loading them
force_map = False               # True: recompute the MAP reconstructions instead of loading them
save_results = True             # save the MAP reconstructions (NIfTI)
analyze_results = True          # save the test-retest mean and SD of the maps (rSD, Eq. 18)

# ---- goodness of fit (Section 2.2.1, Appendix A3), as in run_simulations.py ---------------------------------
# chi^2_{m,n,l} = 2 [l_{m,n,l} - log(sqrt(2 pi) sigma)] (Eq. 21), with l the full Rician negative log-likelihood
# of the measurement (Eq. 9, including the term that does not depend on the parameters).
compute_gof = True

# ---- input files (paths.json) ---------------------------------------------------------------------------------
invivo = get_paths()['invivo']
image_folders = [require(invivo[f'{d}_images_dir'], f'invivo/{d}_images_dir') for d in IN_VIVO_DATASETS]   # test, retest
templatePath = require(invivo['template'], 'invivo/template')                     # defines the HR grid
brainmaskpath = require(invivo['brain_mask'], 'invivo/brain_mask')


# ---- settings shared by the test and retest datasets ---------------------------------------------------------
refimage = 0                    # reference LR image: first file in the folder (the transverse image in our data)
# head mask from the template: voxels where the dictionary matching is done
lr_img, _, _, _, _, lr_dim, _, _, _, _, template, _ = load_lr_dataset(image_folders[0], refimage=refimage, templatePath=templatePath)
headmask = head_mask_from_template(template)
headmask = tc.tensor(headmask, dtype=tc.bool, device=device)

numAngles = lr_img.shape[0]     # M
numEchoes = lr_img.shape[1]     # N
deltaTE = tc.tensor([10.], dtype=dtype, device=device)   # echo spacing [ms]
std_noise = None                # sigma of the normalized images (Appendix A5.3); None: read from normalization.json
if std_noise is None:           # in normalized_images_dir (normalize_image_range.py)
    std_noise = read_sigma()
print(f'sigma = {std_noise:.5g} (normalized images)')

# echo modulation matrices Upsilon(B1+) of the dictionary (SEPG forward model)
_, wGamma, B1_values, _, _ = load_sepg_dictionary(device, ftype=ftype, numEchoes=numEchoes, tb=tb, slice_thickness_ratio=slice_thickness_ratio)

# brain mask Omega: fit of the smooth B1+ field and regularization
if brainmaskpath is not None:
    brain_mask = read_nifti(brainmaskpath, export_all=False).copy()
    brain_mask = clean_brain_mask(brain_mask)
    brain_mask = tc.tensor(brain_mask, dtype=tc.bool, device=device)
else:
    brain_mask = None

if compute_gof:
    # HR WM and GM masks (as in analyze_in_vivo.py), binarized at 0.5
    gof_hr_masks = {
        'WM': read_nifti(require(invivo['wm_mask'], 'invivo/wm_mask'), export_all=False) > 0.5,
        'GM': read_nifti(require(invivo['gm_mask'], 'invivo/gm_mask'), export_all=False) > 0.5,
    }


# ---- reconstructions --------------------------------------------------------------------------------------
# t2spring: T2-SPRING; t2srr_no_te1: T2-SRR without the first echo; t2srr: T2-SRR
modality_list = ['t2spring', 't2srr_no_te1', 't2srr']

for taus_pd in taus_pd_list:
    for modality in modality_list:
        for exp_num, dataset in enumerate(IN_VIVO_DATASETS):
            print(f'{modality}, {dataset} dataset, tau_rho = {taus_pd:g}')
            out_folder = method_folder('in_vivo', taus_pd, dataset, modality)

            ######################################
            # data and operators
            ######################################
            sepg, discard_first_TE, estimateB1 = method_settings(modality)
            # tilde_s: LR images (numAngles, numEchoes, *lr_dim); T_ri2r: rigid transformations from the headers
            tilde_s, T_ri2r, T_r2w, T_si2w, T_s2r, lr_dim, lr_res, factor, hr_dim, hr_res, _, filenames = load_lr_dataset(image_folders[exp_num], refimage=refimage, templatePath=templatePath)
            tilde_s = tc.tensor(tilde_s, dtype=dtype, device=device)

            # motion parameters phi_m (Cayley rotation parameters and translations)
            cay_init, trans_init = affine_to_motion_parameters(T_ri2r)
            affine_init = tc.tensor(np.stack((cay_init, trans_init)), dtype=dtype, device=device)

            # operator A of all LR images, all echoes
            opx, opxT, _, _, _, _, _ = build_sr_operator(
                numEchoes, affine_init, numAngles, hr_dim, lr_dim, device,
                dtype=dtype, discard_first_TE=False, lr_mask=None, tb=tb
            )

            opx_full = opx      # kept for the goodness of fit, as opx is rebuilt below without echo 1

            # operator A_mref of the reference LR image only (initialization)
            opx_singleImage, opxT_singleImage, _, _, _, _, _ = build_sr_operator(
                numEchoes, affine_init[:,0:1,:], 1, hr_dim, lr_dim, device,
                dtype=dtype, discard_first_TE=False, lr_mask=None, tb=tb
            )


            ######################################
            # dictionary-based initialization (Section 2.1.4), from the reference LR image
            ######################################
            augmentation_mask = brain_mask      # added to the matching mask
            nonzeromask = headmask              # voxels where the dictionary matching is done
            apply_smoothing = True              # B1+ from the smooth field (False: voxel-wise global minimum)
            field_kwargs = dict(fit_mask=brain_mask, erode=0, n_fit_max=10**9)   # smooth B1+ field fitted on the brain (Omega)
            show_distribution = False           # True: show the plot of the smooth-field fit
            map_to_hr = True                    # back-project the reference image onto the HR grid (Eq. 13)
            plot_voxel = None                   # index of a voxel whose matching cost is plotted
            plot_kwargs = None

            PD0_hat, R20_hat, T20_hat, B1_hat, B1_idx_hat, hr_mask, adj_tilde_r = dictionary_estimation(
                tilde_s[0:1], opxT_singleImage, deltaTE,  ftype=ftype, opx=opx_singleImage, nonzeromask=nonzeromask, augmentation_mask=augmentation_mask, 
                sepg=sepg, estimateB1=estimateB1, B1_values=B1_values, T_r2w=T_r2w, tb=tb, map_to_hr=map_to_hr, discard_first_TE=discard_first_TE, 
                dtype=dtype, savefolder=out_folder, slice_thickness_ratio=slice_thickness_ratio, force_recon=force_dictionary, 
                apply_smoothing=apply_smoothing, plot_voxel=plot_voxel, plot_kwargs=plot_kwargs, field_kwargs=field_kwargs, show_distribution=show_distribution,
            )

            ######################################
            # MAP estimation (Eq. 12)
            ######################################
            # T2-SRR without the first echo: operator A restricted to echoes 2-N
            if discard_first_TE:
                opx, opxT, _, _, _, _, _ = build_sr_operator(
                    numEchoes, affine_init, numAngles, hr_dim, lr_dim, device,
                    dtype=dtype, discard_first_TE=discard_first_TE, tb=tb
                )

            # tau_R2 from tau_rho and the initial estimates (Eq. 17)
            taus_r2 = estimate_tau_r2(PD0_hat, R20_hat, taus_pd, regType, hr_mask=hr_mask, dtype=dtype)
            taus = (taus_pd, taus_r2, 0.)
            R = build_regularizers(taus, regType, device, dtype=dtype)

            PD_hat, R2_hat, T2_hat, _, _ = map_estimation(
                tilde_s, PD0_hat, R20_hat, deltaTE, wGamma, B1_idx_hat,
                opx, std_noise, noiseDist, regType, R, out_folder, device, 
                sepg=sepg, hr_mask=hr_mask, reparametrize=True,
                estimateB1=estimateB1, discard_first_TE=discard_first_TE, T_r2w=T_r2w,
                force_recon=force_map, dtype=dtype, lr=lr, nitr=nitr, save_results=save_results
            )

            ######################################
            # goodness of fit in the LR domain (Eqs. 21-24), with the prediction A_m r(rho_hat, R2_hat[, B1+_hat])
            # of all echoes and the model of the method, over the echoes the method fitted
            ######################################
            if compute_gof:
                with tc.no_grad():
                    hr_shape = tuple(int(d) for d in hr_dim)
                    # LR masks Omega_m: HR masks projected with A_m (registration included), threshold 0.5
                    gof_lr_masks = {t: project_mask(m, opx_full, numAngles, numEchoes, device)
                                    for t, m in gof_hr_masks.items()}
                    # non-finite values of the maps (outside hr_mask) are set to zero, so that A_m does not spread them
                    _bad = ~(tc.isfinite(PD_hat) & tc.isfinite(R2_hat))
                    PD_gof = tc.where(_bad, tc.zeros_like(PD_hat), PD_hat)
                    R2_gof = tc.where(_bad, tc.zeros_like(R2_hat), R2_hat)
                    if sepg:
                        r_hat = echo_train_model(PD_gof, R2_gof, hr_dim=hr_shape, deltaTE=deltaTE, numEchoes=numEchoes,
                                             wGamma=wGamma, B1_idx=B1_idx_hat)
                    else:
                        r_hat = echo_train_model(PD_gof, R2_gof, hr_dim=hr_shape, deltaTE=deltaTE, numEchoes=numEchoes)
                    r_hat = r_hat.reshape(1, numEchoes, *hr_shape).repeat(numAngles, 1, 1, 1, 1)
                    gof = goodness_of_fit(tilde_s, opx_full(r_hat), std_noise, gof_lr_masks,
                                          discard_first_TE=discard_first_TE)
                    del r_hat
                    gof.update({
                        "sigma": float(std_noise),
                        "fitted_echoes": f"2-{numEchoes}" if discard_first_TE else f"1-{numEchoes}",
                        "refimage": int(refimage),           # index of the reference LR image in chi2_map
                        "eta": int(round(float(lr_res[-1] / hr_res[-1]))),   # anisotropy factor eta (display of the LR map on the HR grid);
                        # not `factor`, which load_lr_dataset returns as hr_res / lr_res when a template is given
                        # LR brain mask, to display the chi^2 map (Figure 7a)
                        "lr_brain_mask": project_mask(brain_mask, opx_full, numAngles, numEchoes, device).cpu(),
                    })
                tc.save(gof, os.path.join(out_folder, 'gof.pt'))


            ######################################
            # running mean and variance over test and retest (Welford's algorithm)
            ######################################
            if analyze_results:
                if exp_num == 0:
                    mc_count = 0

                    PD_hat_mean = tc.zeros_like(PD_hat)
                    PD_hat_M2 = tc.zeros_like(PD_hat)
                    PD0_hat_mean = tc.zeros_like(PD0_hat)
                    PD0_hat_M2 = tc.zeros_like(PD0_hat)

                    R2_hat_mean = tc.zeros_like(R2_hat)
                    R2_hat_M2 = tc.zeros_like(R2_hat)
                    R20_hat_mean = tc.zeros_like(R20_hat)
                    R20_hat_M2 = tc.zeros_like(R20_hat)

                    T2_hat_mean = tc.zeros_like(T2_hat)
                    T2_hat_M2 = tc.zeros_like(T2_hat)
                    T20_hat_mean = tc.zeros_like(T20_hat)
                    T20_hat_M2 = tc.zeros_like(T20_hat)

                    if estimateB1:
                        B1_hat_mean = tc.zeros_like(B1_hat)
                        B1_hat_M2 = tc.zeros_like(B1_hat)

                mc_count += 1

                PD_hat_mean, PD_hat_M2 = welford_update(PD_hat, PD_hat_mean, PD_hat_M2, mc_count)
                PD0_hat_mean, PD0_hat_M2 = welford_update(PD0_hat, PD0_hat_mean, PD0_hat_M2, mc_count)

                R2_hat_mean, R2_hat_M2 = welford_update(R2_hat, R2_hat_mean, R2_hat_M2, mc_count)
                R20_hat_mean, R20_hat_M2 = welford_update(R20_hat, R20_hat_mean, R20_hat_M2, mc_count)

                T2_hat_mean, T2_hat_M2 = welford_update(T2_hat, T2_hat_mean, T2_hat_M2, mc_count)
                T20_hat_mean, T20_hat_M2 = welford_update(T20_hat, T20_hat_mean, T20_hat_M2, mc_count)

                if estimateB1:
                    B1_hat_mean, B1_hat_M2 = welford_update(B1_hat, B1_hat_mean, B1_hat_M2, mc_count)


        ######################################
        # test-retest mean and standard deviation (the rSD of Eq. 18 is computed in analyze_in_vivo.py)
        ######################################
        if analyze_results:
            PD_hat_std = tc.sqrt(PD_hat_M2 / (mc_count))
            PD0_hat_std = tc.sqrt(PD0_hat_M2 / (mc_count))

            R2_hat_std = tc.sqrt(R2_hat_M2 / (mc_count))
            R20_hat_std = tc.sqrt(R20_hat_M2 / (mc_count))

            T2_hat_std = tc.sqrt(T2_hat_M2 / (mc_count))
            T20_hat_std = tc.sqrt(T20_hat_M2 / (mc_count))

            B1_hat_std = tc.sqrt(B1_hat_M2 / (mc_count)) if estimateB1 else None

            stats_dict = {
                "PD_hat_std": PD_hat_std.cpu(),
                "PD_hat_mean": PD_hat_mean.cpu(),

                "PD0_hat_std": PD0_hat_std.cpu(),
                "PD0_hat_mean": PD0_hat_mean.cpu(),

                "R2_hat_std": R2_hat_std.cpu(),
                "R2_hat_mean": R2_hat_mean.cpu(),

                "R20_hat_std": R20_hat_std.cpu(),
                "R20_hat_mean": R20_hat_mean.cpu(),

                "T2_hat_std": T2_hat_std.cpu(),
                "T2_hat_mean": T2_hat_mean.cpu(),

                "T20_hat_std": T20_hat_std.cpu(),
                "T20_hat_mean": T20_hat_mean.cpu(),

            }

            if estimateB1:
                stats_dict.update({
                    "B1_hat_std": B1_hat_std.cpu(),
                    "B1_hat_mean": B1_hat_mean.cpu()
                })

            tc.save(stats_dict, os.path.join(results_folder('in_vivo', taus_pd), f'stats_{modality}.pt'))
