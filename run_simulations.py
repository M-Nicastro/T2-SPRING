"""Monte Carlo simulations (Section 2.2.2).

For each Monte Carlo realization (noise seed), M = 4 LR MS-MESE images are simulated from the BrainWeb ground
truth with the T2-SPRING forward model (Eq. 5), normalized by the WM first-echo signal and corrupted with
Rician noise. Each realization is reconstructed with T2-SRR, T2-SRR without the first echo and T2-SPRING:
dictionary-based initialization (Section 2.1.4), then MAP estimation (Eq. 12).

The ground-truth maps and masks are saved once in <gt_dir>/ground_truth_res1.0mm.pt (read by analyze_simulations.py
and select_tau.py). Results are saved per realization in <results_dir>/simulations/tau_<tau>/realization_<j>/<method>/
(method: t2srr, t2srr_no_te1, t2spring) and reloaded if they exist; the statistics over the realizations in
<results_dir>/simulations/tau_<tau>/. With --analyze_res (default) the script also computes, over all realizations, the voxel-wise bias, SD
and RMSE (Eqs. 18-20) and the goodness of fit (Eqs. 21-24), used by analyze_simulations.py.

Examples:
    python run_simulations.py --gpu 0 --exp_nums 0-24 --no-analyze_res    # reconstructions only
    python run_simulations.py --gpu 1 --exp_nums 25-49 --no-analyze_res
    python run_simulations.py --gpu 0                                       # statistics over all realizations
"""
from utils import (estimate_tau_r2, scale_data_and_add_noise, simulate_lr_data,
                   method_settings, dictionary_estimation, map_estimation, echo_train_model,
                   build_sr_operator, build_regularizers, goodness_of_fit, project_mask, results_folder, method_folder,
                   parse_realizations, welford_update, DEMO)
import torch as tc
import os
import argparse
import numpy as np


parser = argparse.ArgumentParser(description="Monte Carlo simulations: T2-SRR, T2-SRR without the first echo "
                                             "and T2-SPRING")
parser.add_argument('--gpu', type=int, default=0, help='CUDA device number')
parser.add_argument('--total_experiments', type=int, default=50, help='number of Monte Carlo realizations J')
parser.add_argument('--total_batches', type=int, default=1,
                    help='split the realizations into this many batches (with --no-analyze_res)')
parser.add_argument('--batch_idx', type=int, default=0, help='batch to run (zero-based)')
parser.add_argument(
    '--exp_nums',
    type=str,
    nargs='+',
    default=None,
    help="realizations to run: ranges and/or numbers, e.g. --exp_nums 10-20, or --exp_nums 10-20 25 30-32; "
         "range ends are included; overrides the batches",
)
parser.add_argument('--analyze_res', action=argparse.BooleanOptionalAction, default=True,
                    help='compute the Monte Carlo statistics after the runs (--no-analyze_res to skip)')
args = parser.parse_args()


# ---- device ----------------------------------------------------------------------------------------------
device_number = args.gpu
device = f'cuda:{device_number}'
tc.cuda.set_device(device_number)
dtype = tc.float32

analyze_results = args.analyze_res

# ---- saving and loading ------------------------------------------------------------------------------------
force_dictionary = False        # True: recompute the dictionary-based initializations instead of loading them
force_map = False               # True: recompute the MAP reconstructions instead of loading them
save_results = True             # save the MAP reconstructions (NIfTI)
force_gt = False                # True: rebuild the ground-truth maps from BrainWeb
save_global_min_b1 = True       # realization 0 of T2-SPRING: also save the B1+ map of the voxel-wise global
                                # minimum (Fig. A2e)

# ---- signal and acquisition model (Section 2.2.2.1, Appendix A1) -----------------------------------------
tb = 2.0                        # time-bandwidth product of the SLR pulses
slice_thickness_ratio = 1.2     # refocusing / excitation slice thickness
# centered = True: the rotations are applied about the center of the image, so that the M slice orientations
# can be simulated with ease (default False: geometry from the NIfTI headers, as in vivo)
centered = True
ftype = 'ls'                    # SLR filter design (least squares)
factor = 4.                     # anisotropy factor eta (slice thickness / in-plane voxel size)
gt_rounding = False             # round the ground-truth maps (not used in the article)
numEchoes = 16                  # N
numAngles = 4                   # M, slice orientations evenly spread over 180 degrees
deltaTE = tc.tensor([10.], dtype=dtype, device=device)   # echo spacing [ms]
rotationAnglesDist = 'unif'
std_noise_after_scaling = 0.0278   # sigma of the WM-normalized data (SNR = 36)
noiseDist = 'Rician'
regType = 'TV'

# ---- goodness of fit (Section 2.2.1, Appendix A3), computed with --analyze_res ----------------------------
# chi^2_{m,n,l} = 2 [l_{m,n,l} - log(sqrt(2 pi) sigma)] (Eq. 21), with l the full Rician negative log-likelihood
# of the measurement (Eq. 9, including the term that does not depend on the parameters). At high SNR its
# expected value is one when the model is correct.
compute_gof = True
gof_max_exps = None             # number of realizations used; None: all of them


# ---- demo mode (test.py): two realizations, two tau_rho values, two L-BFGS iterations ----------------------------
if DEMO:
    args.total_experiments = 2

# ---- realizations to run -------------------------------------------------------------------------------------
# The statistics (--analyze_res) need all realizations, so batches are used only with --no-analyze_res.
if args.exp_nums is not None:
    exp_nums = parse_realizations(args.exp_nums)
    print(f"Realizations: {exp_nums}")
else:
    tot_exp_num = args.total_experiments
    batch_indices = np.linspace(0, tot_exp_num, args.total_batches+1, dtype=int)
    batch_start = batch_indices[args.batch_idx]
    batch_end = batch_indices[args.batch_idx + 1]

    if not analyze_results:
        exp_nums = list(range(batch_start, batch_end))
        print(f"Batch {args.batch_idx}/{args.total_batches - 1}: realizations {exp_nums}")
    else:
        exp_nums = np.arange(0, tot_exp_num, dtype=int)

# ---- MAP estimation (Eq. 12) -----------------------------------------------------------------------------
nitr = 20                       # maximum number of L-BFGS iterations
lr = 1.0                        # L-BFGS step size
taus_list = [1e-2,]             # tau_rho values; [1e-4, 1e-3, 1e-2, 1e-1, 1] for the selection (select_tau.py)
if DEMO:
    nitr, taus_list = 2, [1e-2, 1e-1]
for taus_pd in taus_list:

    mc_folder = results_folder('simulations', taus_pd)

    # t2spring: T2-SPRING; t2srr_no_te1: T2-SRR without the first echo; t2srr: T2-SRR
    modality_list = ['t2spring', 't2srr_no_te1', 't2srr']
    for modality in modality_list:
        for exp_num in exp_nums:
            print(f'{modality}, realization {exp_num}, tau_rho = {taus_pd:g}')
            out_folder = method_folder('simulations', taus_pd, f'realization_{exp_num}', modality)

            ######################################
            # ground truth and noiseless LR data
            ######################################
            sepg, discard_first_TE, estimateB1 = method_settings(modality)
            # s: noiseless LR images (numAngles, numEchoes, *lr_dim); opx / opxT: operator A of all LR images and
            # its adjoint; opx_SingleImage: A of the reference image only (used for the initialization)
            # masks: 0 WM, 1 GM, 2 head (brain + skull), 3 brain, 4 GM + WM, 5 CSF
            s, ref_wm_tissue, opx, opxT, opx_SingleImage, opxT_SingleImage, wGamma, B1_values, hr_dim, lr_dim, hr_res, lr_res, PDMap, T2Map, R2Map, B1Map, masks = simulate_lr_data(
                factor, numAngles, rotationAnglesDist, numEchoes, deltaTE, tb, device, dtype, ftype=ftype, slice_thickness_ratio=slice_thickness_ratio, 
                centered=centered, force_gt_generation=force_gt, gt_rounding=gt_rounding
            )
            head_mask = tc.as_tensor(masks[2], dtype=tc.bool, device=device)
            brain_mask = tc.as_tensor(masks[3], dtype=tc.bool, device=device)
            opx_full = opx      # all echoes; kept for the goodness of fit, as opx is rebuilt below without echo 1

            ######################################
            # WM normalization and Rician noise (one noise realization per exp_num)
            ######################################
            tilde_s, std_noise_after_scaling = scale_data_and_add_noise(s, ref_wm_tissue, noiseDist=noiseDist, std_noise_after_scaling=std_noise_after_scaling, seed=exp_num)

            ######################################
            # dictionary-based initialization (Section 2.1.4), from the reference LR image (psi_y = 0 deg,
            # the first one here, as the angles are ordered from 0 deg)
            ######################################
            augmentation_mask = brain_mask      # added to the matching mask
            nonzeromask = head_mask             # voxels where the dictionary matching is done
            field_kwargs = dict(fit_mask=brain_mask, erode=0, n_fit_max=10**9)   # smooth B1+ field fitted on the brain (Omega)
            PD0_hat, R20_hat, T20_hat, B1_hat, B1_idx_hat, hr_mask, adj_tilde_r = dictionary_estimation(
                tilde_s[0:1], opxT_SingleImage, deltaTE, opx=opx_SingleImage, nonzeromask=nonzeromask, augmentation_mask=augmentation_mask,
                sepg=sepg, estimateB1=estimateB1, B1_values=B1_values, tb=tb, slice_thickness_ratio=slice_thickness_ratio,
                discard_first_TE=discard_first_TE, dtype=dtype, savefolder=out_folder,
                force_recon=force_dictionary, 
                apply_smoothing=True, field_kwargs=field_kwargs)

            if save_global_min_b1 and modality == 't2spring' and exp_num == 0:
                # Fig. A2e: B1+ from the global minimum of each voxel (no smooth field), same data and settings;
                # saved in realization_0/t2spring/global_min/B1_hat.nii.gz
                dictionary_estimation(
                    tilde_s[0:1], opxT_SingleImage, deltaTE, opx=opx_SingleImage, nonzeromask=nonzeromask, augmentation_mask=augmentation_mask,
                    sepg=sepg, estimateB1=estimateB1, B1_values=B1_values, tb=tb, slice_thickness_ratio=slice_thickness_ratio,
                    discard_first_TE=discard_first_TE, dtype=dtype, savefolder=os.path.join(out_folder, 'global_min'),
                    force_recon=force_dictionary, apply_smoothing=False)

            ######################################
            # MAP estimation (Eq. 12)
            ######################################
            # T2-SRR without the first echo: operator A restricted to echoes 2-N
            if discard_first_TE:
                opx, opxT, _, _, _, _, _ = build_sr_operator(
                    numEchoes, rotationAnglesDist, numAngles, hr_dim, lr_dim, device,
                    discard_first_TE=discard_first_TE, centered=centered, dtype=dtype, tb=tb
                )

            # tau_R2 from tau_rho and the initial estimates (Eq. 17)
            taus_r2 = estimate_tau_r2(PD0_hat, R20_hat, taus_pd, regType, hr_mask=hr_mask)
            taus = (taus_pd, taus_r2, 0.)
            R = build_regularizers(taus, regType, device, dtype=dtype)

            PD_hat, R2_hat, T2_hat, _, _ = map_estimation(
                tilde_s, PD0_hat, R20_hat, deltaTE, wGamma, B1_idx_hat,
                opx, std_noise_after_scaling, noiseDist, regType, R, out_folder, device,
                hr_mask=hr_mask,
                sepg=sepg, estimateB1=estimateB1, discard_first_TE=discard_first_TE, reparametrize=True,
                force_recon=force_map, dtype=dtype, lr=lr, nitr=nitr, save_results=save_results
            )


            ######################################
            # running mean and variance over the realizations (Welford's algorithm)
            ######################################
            if analyze_results:
                if exp_num == exp_nums[0]:
                    mc_count = 0

                    PD_hat_mean = tc.zeros_like(PD_hat)
                    PD_hat_M2 = tc.zeros_like(PD_hat)
                    R2_hat_mean = tc.zeros_like(R2_hat)
                    R2_hat_M2 = tc.zeros_like(R2_hat)
                    T2_hat_mean = tc.zeros_like(T2_hat)
                    T2_hat_M2 = tc.zeros_like(T2_hat)

                    PD0_hat_mean = tc.zeros_like(PD0_hat)
                    PD0_hat_M2 = tc.zeros_like(PD0_hat)
                    R20_hat_mean = tc.zeros_like(R20_hat)
                    R20_hat_M2 = tc.zeros_like(R20_hat)
                    T20_hat_mean = tc.zeros_like(T20_hat)
                    T20_hat_M2 = tc.zeros_like(T20_hat)

                    if estimateB1:
                        B1_hat_mean = tc.zeros_like(B1_hat)
                        B1_hat_M2 = tc.zeros_like(B1_hat)


                mc_count += 1

                PD_hat_mean, PD_hat_M2 = welford_update(PD_hat, PD_hat_mean, PD_hat_M2, mc_count)
                PD0_hat_mean, PD0_hat_M2 = welford_update(PD0_hat, PD0_hat_mean, PD0_hat_M2, mc_count)

                T2_hat_mean, T2_hat_M2 = welford_update(T2_hat, T2_hat_mean, T2_hat_M2, mc_count)
                T20_hat_mean, T20_hat_M2 = welford_update(T20_hat, T20_hat_mean, T20_hat_M2, mc_count)

                R2_hat_mean, R2_hat_M2 = welford_update(R2_hat, R2_hat_mean, R2_hat_M2, mc_count)
                R20_hat_mean, R20_hat_M2 = welford_update(R20_hat, R20_hat_mean, R20_hat_M2, mc_count)

                if estimateB1:
                    B1_hat_mean, B1_hat_M2 = welford_update(B1_hat, B1_hat_mean, B1_hat_M2, mc_count)

                ######################################
                # goodness of fit in the LR domain (Eqs. 21-24), with the prediction A_m r(rho_hat, R2_hat[, B1+_hat])
                # of all echoes and the model of the method, over the echoes the method fitted
                ######################################
                if compute_gof and (gof_max_exps is None or mc_count <= gof_max_exps):
                    if mc_count == 1:
                        # LR WM and GM masks Omega_m: HR masks projected with A_m, threshold 0.5
                        gof_lr_masks = {t: project_mask(masks[i], opx_full, numAngles, numEchoes, device)
                                        for t, i in (('WM', 0), ('GM', 1))}
                        gof_chi2_sum = 0.
                        gof_tissue_median = {t: [] for t in gof_lr_masks}
                        gof_per_echo = {t: [] for t in gof_lr_masks}
                    with tc.no_grad():
                        hr_shape = tuple(int(d) for d in hr_dim)
                        if sepg:
                            r_hat = echo_train_model(PD_hat, R2_hat, hr_dim=hr_shape, deltaTE=deltaTE, numEchoes=numEchoes,
                                                 wGamma=wGamma, B1_idx=B1_idx_hat)
                        else:
                            r_hat = echo_train_model(PD_hat, R2_hat, hr_dim=hr_shape, deltaTE=deltaTE, numEchoes=numEchoes)
                        r_hat = r_hat.reshape(1, numEchoes, *hr_shape).repeat(numAngles, 1, 1, 1, 1)
                        gof = goodness_of_fit(tilde_s, opx_full(r_hat), std_noise_after_scaling, gof_lr_masks,
                                              discard_first_TE=discard_first_TE)
                        del r_hat
                    gof_chi2_sum = gof_chi2_sum + gof['chi2_map']
                    for t in gof_lr_masks:
                        gof_tissue_median[t].append(gof['chi2_tissue_median'][t])
                        gof_per_echo[t].append(gof['chi2_per_echo'][t])

        ######################################
        # Monte Carlo statistics over all realizations (absolute values; the analysis normalizes them, Eqs. 18-20)
        ######################################
        if analyze_results:
            # bias of the mean estimate
            PD_hat_bias = PD_hat_mean - PDMap
            PD0_hat_bias = PD0_hat_mean - PDMap
            R2_hat_bias = R2_hat_mean - R2Map
            R20_hat_bias = R20_hat_mean - R2Map
            T2_hat_bias = T2_hat_mean - T2Map
            T20_hat_bias = T20_hat_mean - T2Map

            B1_hat_bias = B1_hat_mean - B1Map if estimateB1 else None

            # standard deviation across realizations (1/J normalization, as in Eq. 18)
            PD_hat_std = tc.sqrt(PD_hat_M2 / (mc_count))
            PD0_hat_std = tc.sqrt(PD0_hat_M2 / (mc_count))
            R2_hat_std = tc.sqrt(R2_hat_M2 / (mc_count))
            R20_hat_std = tc.sqrt(R20_hat_M2 / (mc_count))
            T2_hat_std = tc.sqrt(T2_hat_M2 / (mc_count))
            T20_hat_std = tc.sqrt(T20_hat_M2 / (mc_count))
            B1_hat_std = tc.sqrt(B1_hat_M2 / (mc_count)) if estimateB1 else None

            # RMSE^2 = bias^2 + SD^2
            PD_hat_rmse = tc.sqrt(PD_hat_bias ** 2 + PD_hat_std ** 2)
            PD0_hat_rmse = tc.sqrt(PD0_hat_bias ** 2 + PD0_hat_std ** 2)
            R2_hat_rmse = tc.sqrt(R2_hat_bias ** 2 + R2_hat_std ** 2)
            R20_hat_rmse = tc.sqrt(R20_hat_bias ** 2 + R20_hat_std ** 2)
            T2_hat_rmse = tc.sqrt(T2_hat_bias ** 2 + T2_hat_std ** 2)
            T20_hat_rmse = tc.sqrt(T20_hat_bias ** 2 + T20_hat_std ** 2)
            B1_hat_rmse = tc.sqrt(B1_hat_bias ** 2 + B1_hat_std ** 2) if estimateB1 else None

            stats_dict = {
                "PD_hat_bias": PD_hat_bias.cpu(),
                "PD_hat_std": PD_hat_std.cpu(),
                "PD_hat_rmse": PD_hat_rmse.cpu(),

                "PD0_hat_bias": PD0_hat_bias.cpu(),
                "PD0_hat_std": PD0_hat_std.cpu(),
                "PD0_hat_rmse": PD0_hat_rmse.cpu(),

                "R2_hat_bias": R2_hat_bias.cpu(),
                "R2_hat_std": R2_hat_std.cpu(),
                "R2_hat_rmse": R2_hat_rmse.cpu(),

                "R20_hat_bias": R20_hat_bias.cpu(),
                "R20_hat_std": R20_hat_std.cpu(),
                "R20_hat_rmse": R20_hat_rmse.cpu(),

                "T2_hat_bias": T2_hat_bias.cpu(),
                "T2_hat_std": T2_hat_std.cpu(),
                "T2_hat_rmse": T2_hat_rmse.cpu(),

                "T20_hat_bias": T20_hat_bias.cpu(),
                "T20_hat_std": T20_hat_std.cpu(),
                "T20_hat_rmse": T20_hat_rmse.cpu(),
            }

            if estimateB1:
                stats_dict.update({
                    "B1_hat_bias": B1_hat_bias.cpu(),
                    "B1_hat_std": B1_hat_std.cpu(),
                    "B1_hat_rmse": B1_hat_rmse.cpu(),
                })

            tc.save(stats_dict, os.path.join(mc_folder, f'stats_{modality}.pt'))

            # maps of the last realization and means over all realizations
            last_realization = {
                "PD_hat": PD_hat.cpu(),
                "PD0_hat": PD0_hat.cpu(),
                "PD_hat_mean": PD_hat_mean.cpu(),
                "PD0_hat_mean": PD0_hat_mean.cpu(),
                "R2_hat": R2_hat.cpu(),
                "R2_hat_mean": R2_hat_mean.cpu(),
                "R20_hat_mean": R20_hat_mean.cpu(),
                "R20_hat": R20_hat.cpu(),
                "T2_hat": T2_hat.cpu(),
                "T20_hat": T20_hat.cpu(),
                "T2_hat_mean": T2_hat_mean.cpu(),
                "T20_hat_mean": T20_hat_mean.cpu(),
                "B1mask": hr_mask.cpu(),
            }

            if estimateB1:
                last_realization["B1_hat"] = B1_hat.cpu()
                last_realization["B1_hat_mean"] = B1_hat_mean.cpu()

            tc.save(last_realization, os.path.join(mc_folder, f'last_realization_{modality}.pt'))

            # goodness of fit, J = number of realizations used
            if compute_gof:
                n_gof = mc_count if gof_max_exps is None else min(mc_count, gof_max_exps)
                gof_dict = {
                    "sigma": float(std_noise_after_scaling),
                    "n_realizations": n_gof,
                    "fitted_echoes": f"2-{numEchoes}" if discard_first_TE else f"1-{numEchoes}",
                    "refimage": 0,                                       # reference LR image (psi_y = 0)
                    "chi2_map": gof_chi2_sum / n_gof,                    # mean chi^2_{m,l} map (Eq. 22), (numAngles, *lr)
                    "chi2_tissue_median": {t: tc.stack(v) for t, v in gof_tissue_median.items()},  # Eq. 23, (J, numAngles)
                    "chi2_per_echo": {t: tc.stack(v) for t, v in gof_per_echo.items()},            # Eq. 24, (J, numEchoes)
                }
                tc.save(gof_dict, os.path.join(mc_folder, f'gof_{modality}.pt'))
