"""Inter-scan motion correction of the in-vivo LR MS-MESE images (Appendix A5.4, Eq. 46).

All LR images (test and retest) are registered jointly by fitting the T2-SRR forward model to all echoes:

    s~_{m,n} ~= D(eta) G(phi_m) [rho * exp(-TE_n * R2)],

with one rigid transformation phi_m per LR image, shared by its echoes, estimated together with auxiliary HR
rho and R2 maps. The operator is the one of the reconstructions (build_sr_operator). The first LR image (in our data,
the transverse image of the test dataset) is kept fixed, which removes the ambiguity of the reference frame.
Initialization (--init dictionary, default): as in the main framework (Section 2.1.4), the rho and R2 maps are
initialized by dictionary matching on the normalized back-projection (Eq. 13) of the fixed reference LR image, with
the mono-exponential dictionary (as for T2-SRR, consistent with the registration model; create_dictionary.py must
have been run for --tb). --init loglinear: log-linear fit of the back-projection of all LR images (previous version).

Input: the LR images intensity-normalized by normalize_image_range.py (folder normalized_images_dir in paths.json);
sigma is read from its normalization.json unless given with --sigma.

Data term (--data-term rician, default): as in the MAP estimation (Eqs. 9 and 12), sigma^2 times the Rician negative
log-likelihood of the LR images, with sigma the noise level of the normalized input images;
--data-term gaussian: 0.5 * sum of squared residuals.

As in the MAP estimation, the optimization variables are rho and R2 divided by the maximum of their initial maps,
and the scaled R2 is expressed through a softplus of width --r2-soft (0.05), so that R2 stays positive.

The rho and R2 maps are regularized with the same upwind total variation (TV) as the MAP estimation of the main
framework (Eq. 12): 2 tau_rho TV(rho) + 2 tau_R2 TV(R2) (within the brain mask with --use-brain-mask), with tau_R2 coupled to tau_rho
as in Eq. 17, evaluated at the initial maps, unless given explicitly.

Optimization (Adam), two schemes (--scheme):
  joint : the first --map-only-steps iterations update only the maps; all later iterations update maps and motion
          parameters jointly, from the gradients at the same point;
  bcd   : block coordinate descent: cycles of --bcd-map-steps iterations on the maps (motion fixed) followed by
          --bcd-motion-steps iterations on the motion parameters (maps fixed), repeated up to --steps iterations.
The gradients of the data term are computed explicitly, not by automatic differentiation through the warping;
those of the TV terms by automatic differentiation.

The mono-exponential model is sufficient for the registration but not for T2 mapping: the auxiliary maps are
saved only for inspection. The registered LR images are written as mc_<original name> with updated headers
(the data are not resampled). Units here: TE in s, R2 in 1/s.
"""
import argparse
import os
from pathlib import Path

from utils import (get_paths, load_lr_dataset, dictionary_estimation, rician_nll, smooth_binary_mask, build_sr_operator, build_regularizers,
                   estimate_tau_r2, warp_affine_gradient, affine_to_motion_parameters,
                   cayley_to_rotation_matrix, write_nifti, read_nifti, read_sigma, read_normalization, DEMO)

import numpy as np
import torch as tc



def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    invivo = get_paths()['invivo']           # defaults from paths.json
    p.add_argument('--images', default=invivo.get('normalized_images_dir'),
                   help='folder with all LR images, intensity-normalized by normalize_image_range.py '
                        '(paths.json: normalized_images_dir)')
    p.add_argument('--template', default=invivo.get('template'), help='HR template (defines the HR grid)')
    p.add_argument('--brain-mask', default=invivo.get('registration_brain_mask'), help='HR brain mask')
    p.add_argument('--use-brain-mask', action=argparse.BooleanOptionalAction, default=True,
                   help='restrict the registration to the brain (default): data term on the LR brain masks (HR brain '
                        'mask projected with the initial motion, threshold 0.5), maps and TV within the HR brain '
                        'mask. --no-use-brain-mask: no mask (whole field of view)')
    p.add_argument('--output', default=invivo.get('registration_output_dir'), help='output folder')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--delta-te-ms', type=float, default=10.0, help='echo spacing [ms]')
    p.add_argument('--first-te-ms', type=float, default=10.0, help='first echo time [ms]')
    p.add_argument('--te-ms', nargs='+', type=float, default=None, help='explicit TE list in ms (overrides first/delta)')
    p.add_argument('--echo-indices', default='all', help='echoes used for the registration: 0-based comma-separated indices, or all')
    p.add_argument('--tb', type=float, default=2.0, help='time-bandwidth product of the slice profile (as in run_in_vivo.py)')
    p.add_argument('--steps', type=int, default=4 if DEMO else 100, help='number of Adam iterations')
    p.add_argument('--init', choices=['dictionary', 'loglinear'], default='dictionary',
                   help='initialization of the maps: dictionary matching on the reference LR image (mono-exponential '
                        'dictionary, Section 2.1.4) or log-linear fit of all LR images')
    p.add_argument('--scheme', choices=['joint', 'bcd'], default='joint',
                   help='joint: maps and motion updated together after --map-only-steps; '
                        'bcd: block coordinate descent (alternating map and motion blocks)')
    p.add_argument('--map-only-steps', type=int, default=2 if DEMO else 10,
                   help='joint scheme: first iterations in which only the maps are updated')
    p.add_argument('--bcd-map-steps', type=int, default=2 if DEMO else 10,
                   help='bcd scheme: iterations on the maps (motion fixed) in each cycle')
    p.add_argument('--bcd-motion-steps', type=int, default=1 if DEMO else 10,
                   help='bcd scheme: iterations on the motion parameters (maps fixed) in each cycle')
    p.add_argument('--lr-maps', type=float, default=0.01,
                   help='Adam step size of the map variables, shared by rho and R2: both are scaled by the maximum '
                        'of their initial map, as in the MAP estimation, so that one step size applies to both')
    p.add_argument('--data-term', choices=['rician', 'gaussian'], default='rician',
                   help='rician (default): sigma^2 times the Rician negative log-likelihood, as in the MAP '
                        'estimation (Eqs. 9 and 12); gaussian: 0.5 * sum of squared residuals')
    p.add_argument('--sigma', type=float, default=None,
                   help='noise standard deviation sigma of the normalized LR images, used by the Rician data term; '
                        'default: read from normalization.json in the input folder (normalize_image_range.py)')
    p.add_argument('--r2-soft', type=float, default=0.05,
                   help='width omega of the softplus of the scaled R2, as in the MAP estimation (map_estimation)')
    p.add_argument('--lr-rot', type=float, default=0.0003, help='Adam step size of the Cayley rotation parameters')
    p.add_argument('--lr-trans', type=float, default=0.01, help='Adam step size of the translations [HR voxels]')
    p.add_argument('--tau-rho', type=float, default=1e-2,
                   help='weight tau_rho of the TV regularization of rho (as in Eq. 12; 0: no regularization). '
                        'The default is the value of the main framework, which assumes LR images intensity-'
                        'normalized by their WM first-echo signal (Appendix A5.2)')
    p.add_argument('--tau-r2', type=float, default=None,
                   help='weight tau_R2 of the TV regularization of R2; default: coupled to tau_rho as in Eq. 17, '
                        'evaluated at the initial maps')
    p.add_argument('--min-t2-ms', type=float, default=20.0, help='lower bound of the initial T2 [ms]')
    p.add_argument('--max-t2-ms', type=float, default=500.0, help='upper bound of the initial T2 [ms]')
    p.add_argument('--log-every', type=int, default=1 if DEMO else 10, help='print the cost every this many iterations')
    p.add_argument('--no-export-lr', action='store_true', help='do not write the registered LR images')
    return p.parse_args()


def make_affine(rot, trans, fixed_rot, fixed_trans):
    """Motion parameters of all LR images, shape (2, nstack, 3): the fixed first image, then the moving ones."""
    fixed = tc.stack((fixed_rot, fixed_trans), dim=0).unsqueeze(1)
    if rot.shape[0] == 0:
        return fixed
    movable = tc.stack((rot, trans), dim=0)
    return tc.cat((fixed, movable), dim=1)


def derivative_for_moving_stacks(deriv, residual, num_stacks):
    """Gradient of the data term with respect to the 3 motion parameters of each moving LR image, (nstack - 1, 3):
    the derivative of A_m(phi_m) r is multiplied by the residual of the same LR image m only.
    dAdtheta returns (nstack - 1, 3, nvox); the other two layouts are accepted as well."""
    nmov = num_stacks - 1
    nvox = residual[0].numel()
    d = deriv.reshape(deriv.shape[0], deriv.shape[1], -1) if deriv.ndim >= 3 else deriv
    if d.shape == (3, nmov, nvox):
        return tc.einsum('pan,an->ap', d, residual[1:].reshape(nmov, nvox))
    if d.shape == (nmov, 3, nvox):
        return tc.einsum('apn,an->ap', d, residual[1:].reshape(nmov, nvox))
    if d.shape == (nmov, nvox, 3):
        return tc.einsum('anp,an->ap', d, residual[1:].reshape(nmov, nvox))
    raise RuntimeError(f'Unexpected dAdtheta shape {tuple(deriv.shape)}; expected one of '
                       f'(3,{nmov},{nvox}), ({nmov},3,{nvox}), ({nmov},{nvox},3). '
                       'Inspect build_sr_operator/dAdtheta output before adjusting this convention.')


def run(args):
    if args.device.startswith('cuda') and not tc.cuda.is_available():
        raise RuntimeError('CUDA requested but not available; try --device cpu')
    device = tc.device(args.device)
    dtype = tc.float32
    os.makedirs(args.output, exist_ok=True)

    (lr_images, T_ri2r, T_r2w, T_si2w, T_s2r, lr_dim, lr_res,
     factor, hr_dim, hr_res, template, filenames) = load_lr_dataset(
        args.images, templatePath=args.template)
    lr_images = tc.as_tensor(lr_images, dtype=dtype, device=device)
    if lr_images.ndim != 5:
        raise ValueError(f'Expected [stack, echo, x, y, z], got {tuple(lr_images.shape)}')
    nstack, necho = lr_images.shape[:2]
    if nstack < 2:
        raise ValueError('This script expects at least 2 differently oriented LR stacks')
    if args.te_ms is None:
        all_te_ms = args.first_te_ms + args.delta_te_ms * np.arange(necho)
    else:
        all_te_ms = np.asarray(args.te_ms, dtype=float)
        if len(all_te_ms) != necho:
            raise ValueError(f'Expected {necho} TEs, got {len(all_te_ms)}')
    if np.any(all_te_ms <= 0):
        raise ValueError('TE values must be positive')
    ids = list(range(necho)) if args.echo_indices.lower() == 'all' else [int(x) for x in args.echo_indices.split(',')]
    if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= necho:
        raise ValueError('Invalid --echo-indices')
    te = tc.as_tensor(all_te_ms[ids] / 1000.0, dtype=dtype, device=device)
    y = lr_images[:, ids, ...]

    if args.use_brain_mask:
        if not (args.brain_mask and Path(args.brain_mask).exists()):
            raise FileNotFoundError('--use-brain-mask needs an existing --brain-mask')
        mask_np = read_nifti(args.brain_mask, export_all=False).copy()
        mask_np = smooth_binary_mask(mask_np)
        hr_mask = tc.as_tensor(mask_np, dtype=tc.bool, device=device)
        if tuple(hr_mask.shape) != tuple(hr_dim):
            raise ValueError(f'HR mask shape {tuple(hr_mask.shape)} != HR grid {tuple(hr_dim)}')
    else:
        hr_mask = tc.ones(tuple(hr_dim), dtype=tc.bool, device=device)

    cays, trans = affine_to_motion_parameters(T_ri2r)
    init_affine = tc.as_tensor(np.stack((cays, trans)), dtype=dtype, device=device)

    # input images: intensity-normalized by normalize_image_range.py (Appendix A5.2); sigma refers to that scale
    if args.sigma is None and args.data_term == 'rician':
        args.sigma = read_sigma(args.images)
        print(f'sigma = {args.sigma:.5g} (normalization.json of the input folder)', flush=True)
    try:
        norm_factor = float(read_normalization(args.images)['scaling_factor'])
    except (FileNotFoundError, KeyError):
        norm_factor = float('nan')
    if init_affine.shape != (2, nstack, 3):
        raise ValueError(f'Unexpected initial affine shape: {tuple(init_affine.shape)}')
    fixed_rot = init_affine[0, 0].clone()
    fixed_trans = init_affine[1, 0].clone()
    rot = init_affine[0, 1:].clone().detach().requires_grad_(True)
    translation = init_affine[1, 1:].clone().detach().requires_grad_(True)

    def make_operators(lr_mask=None):
        # A maps one HR image (*hr_dim) to all LR images (nstack, *lr_dim); A_T is its adjoint (summed over the
        # LR images); dAdtheta is the derivative of A with respect to the motion parameters.
        opx, opxT, D, B, _, _, _ = build_sr_operator(
            1, init_affine, nstack, hr_dim, lr_dim, str(device),
            tb=args.tb,
            lr_mask=None if lr_mask is None else lr_mask.unsqueeze(1), dtype=dtype)

        def A(x, affine=init_affine):
            x = x.reshape(1, 1, *hr_dim).repeat(nstack, 1, 1, 1, 1)
            return opx(x, cayley=affine).reshape(nstack, *lr_dim)

        def A_T(y_lr, affine=init_affine):
            y_lr = y_lr.reshape(nstack, 1, *lr_dim)
            return opxT(y_lr, cayley=affine).sum(dim=(0, 1))

        def dAdtheta(x, affine):
            n = affine.shape[1]
            d_rot, d_trans = warp_affine_gradient(
                x, hr_dim, str(device), affine, dtype=dtype)
            d_rot = D(B(d_rot)).reshape((n, 3, -1))
            d_trans = D(B(d_trans)).reshape((n, 3, -1))
            return d_rot, d_trans

        return A, A_T, dAdtheta

    # LR brain masks: the HR mask projected once with the initial motion parameters, then kept fixed in the
    # coordinates of the measured LR images. They are applied inside A and to the residuals, so that the data term
    # and all its derivatives use the same voxels.
    # With --no-use-brain-mask: no mask, the data term covers all LR voxels and the maps the whole HR grid.
    if args.use_brain_mask:
        A0, _, _ = make_operators()
        with tc.no_grad():
            lr_mask = A0(hr_mask.to(dtype), affine=init_affine) > 0.5
        A, A_T, dAdtheta = make_operators(lr_mask=lr_mask)
        mask_float = lr_mask.to(dtype)
    else:
        A, A_T, dAdtheta = make_operators()
        mask_float = tc.ones_like(y[:, 0])
    print(f'brain mask: {"used" if args.use_brain_mask else "not used (whole field of view)"}', flush=True)
    nmeasure = (mask_float.sum() * len(ids)).clamp_min(1.0)

    # data term: sigma^2 * Rician NLL (default, as in the MAP estimation) or 0.5 * squared residuals
    rician = args.data_term == 'rician'
    sigma = float(args.sigma) if args.sigma is not None else 1.0   # unused by the Gaussian data term
    sigma2 = sigma ** 2
    print(f'data term: {args.data_term}' + (f' (sigma = {sigma:g})' if rician else ''), flush=True)

    def init_loglinear():
        """Normalized back-projection of each echo of all LR images onto the HR grid (as in Eq. 13), then a
        log-linear least-squares fit of the mono-exponential decay in each HR voxel (R2 in 1/s)."""
        sensitivity = A_T(mask_float, affine=init_affine).clamp_min(1e-4)
        backproj = tc.stack([
            A_T(y[:, j] * mask_float, affine=init_affine) / sensitivity
            for j in range(len(ids))], dim=0)
        if len(ids) >= 2:
            log_signal = backproj.clamp_min(1e-4).log()
            te_center = te - te.mean()
            denom = (te_center ** 2).sum().clamp_min(1e-9)
            r2_0 = -(te_center[:, None, None, None] * log_signal).sum(0) / denom
            r2_0 = r2_0.clamp(min=1000.0/args.max_t2_ms, max=1000.0/args.min_t2_ms)
            rho_0 = (log_signal.mean(0) + te.mean() * r2_0).exp()
        else:
            r2_0 = tc.full(tuple(hr_dim), 12.0, device=device, dtype=dtype)
            rho_0 = backproj[0] * tc.exp(te[0] * r2_0)
        return rho_0, r2_0

    def init_dictionary():
        """Dictionary-based initialization of the main framework (Section 2.1.4) with the mono-exponential
        dictionary: matching on the normalized back-projection (Eq. 13) of the fixed reference LR image (index 0),
        then least-squares rho. The dictionary assumes TE_n = n * delta_TE and all echoes."""
        if ids != list(range(necho)) or not np.allclose(all_te_ms, args.delta_te_ms * np.arange(1, necho + 1)):
            raise ValueError('--init dictionary needs all echoes and TE_n = n * delta_TE '
                             '(use --init loglinear otherwise)')
        opx_ref, opxT_ref, _, _, _, _, _ = build_sr_operator(
            necho, init_affine[:, 0:1, :], 1, hr_dim, lr_dim, str(device), tb=args.tb, dtype=dtype)
        delta_te = tc.tensor([args.delta_te_ms], dtype=dtype, device=device)
        rho_0, r2_0_ms, _, _, _, _, _ = dictionary_estimation(
            lr_images[0:1], opxT_ref, delta_te, opx=opx_ref, nonzeromask=hr_mask, tb=args.tb,
            sepg=False, estimateB1=False, discard_first_TE=False, apply_smoothing=False,
            map_to_hr=True, savefolder=None, dtype=dtype)
        r2_0 = (r2_0_ms * 1000.0).clamp(min=1000.0/args.max_t2_ms, max=1000.0/args.min_t2_ms)   # 1/ms -> 1/s
        return rho_0.to(dtype), r2_0.to(dtype)

    # initial maps; outside the brain mask rho = 0 and R2 = 12 1/s, kept fixed during the optimization
    with tc.no_grad():
        rho_init, r2_init = init_dictionary() if args.init == 'dictionary' else init_loglinear()
        rho_init = tc.where(hr_mask, rho_init.clamp_min(0), tc.zeros_like(rho_init))
        r2_init = tc.where(hr_mask, r2_init, tc.full_like(r2_init, 12.0))
    print(f'initialization: {args.init}', flush=True)

    # optimization variables, as in the MAP estimation (map_estimation, reparametrize=True): rho and R2 divided by
    # the maximum of their initial maps, and the scaled R2 expressed through a softplus,
    #     R2 = r2_scale * omega * log(1 + exp(nu / omega)),
    # so that R2 stays positive. Outside the brain mask the maps are kept fixed (rho = 0, R2 = 12 1/s).
    omega = float(args.r2_soft)
    # scaling as in map_estimation: maximum of the initial map over the whole HR grid
    rho_scale = rho_init.max().clamp_min(1e-12)
    r2_scale = r2_init.max().clamp_min(1e-12)

    def inv_softplus(u):                                  # nu such that omega * softplus(nu / omega) = u
        v = (u / omega).clamp_min(1e-6)
        return omega * (v + tc.log(-tc.expm1(-v)))

    def maps_from_vars(xr, nu):
        return xr * rho_scale, r2_scale * omega * tc.nn.functional.softplus(nu / omega)

    xr = (rho_init / rho_scale).clone().detach().requires_grad_(True)
    nu = inv_softplus(r2_init / r2_scale).clone().detach().requires_grad_(True)
    nu_out = inv_softplus(tc.tensor(12.0, device=device, dtype=dtype) / r2_scale)   # R2 = 12 1/s outside the mask
    with tc.no_grad():
        rho, r2 = maps_from_vars(xr, nu)

    # TV regularization of the main framework (build_regularizers: upwind TV), within the brain mask; the weights
    # are those of Eq. 12, divided by nmeasure like the data term, so that tau_rho and tau_R2 have the same
    # meaning as in the MAP estimation (data term 0.5 * sum of squared residuals + 2 tau TV)
    tau_rho = float(args.tau_rho)
    if args.tau_r2 is not None:
        tau_r2 = float(args.tau_r2)
    elif tau_rho > 0:
        tau_r2 = float(estimate_tau_r2(rho_init, r2_init, tau_rho, 'TV', hr_mask=hr_mask, dtype=dtype))   # Eq. 17
    else:
        tau_r2 = 0.
    print(f'TV regularization: tau_rho = {tau_rho:g}, tau_R2 = {tau_r2:g}', flush=True)
    R = build_regularizers((tau_rho, tau_r2, 0.), 'TV', device, dtype=dtype)
    mask_reg = hr_mask.to(dtype)

    def tv_loss(rho_v, r2_v):
        reg = tc.zeros((), device=device, dtype=dtype)
        if tau_rho > 0:
            reg = reg + 2. * tc.norm(R[0](rho_v) * mask_reg, p=1) / nmeasure
        if tau_r2 > 0:
            reg = reg + 2. * tc.norm(R[1](r2_v) * mask_reg, p=1) / nmeasure
        return reg

    optimizer_maps = tc.optim.Adam([
        {'params': [xr, nu], 'lr': args.lr_maps},
    ])
    optimizer_motion = tc.optim.Adam([
        {'params': [rot], 'lr': args.lr_rot},
        {'params': [translation], 'lr': args.lr_trans},
    ])

    # which blocks are updated at each iteration
    if args.scheme == 'bcd':
        cycle = args.bcd_map_steps + args.bcd_motion_steps
        if args.bcd_map_steps < 1 or args.bcd_motion_steps < 1:
            raise ValueError('--bcd-map-steps and --bcd-motion-steps must be >= 1')

        def blocks(step):
            maps_block = (step % cycle) < args.bcd_map_steps
            return maps_block, not maps_block                   # (update maps, update motion)
        print(f'scheme: block coordinate descent, cycles of {args.bcd_map_steps} map + '
              f'{args.bcd_motion_steps} motion iterations', flush=True)
    else:
        def blocks(step):
            return True, step >= args.map_only_steps
        print(f'scheme: joint, {args.map_only_steps} map-only iterations', flush=True)

    # cost: data term over the masked LR voxels (Eq. 46; sigma^2 * Rician NLL or 0.5 * squared residuals) + TV;
    # data-term gradients computed explicitly with A_T and dAdtheta (no automatic differentiation through the
    # warping), TV gradients by automatic differentiation
    history = []
    for step in range(args.steps):
        update_maps, update_motion = blocks(step)
        optimizer_maps.zero_grad(set_to_none=True)
        optimizer_motion.zero_grad(set_to_none=True)
        with tc.no_grad():
            rho, r2 = maps_from_vars(xr, nu)              # physical maps (R2 in 1/s) at the current variables
            affine = make_affine(rot, translation, fixed_rot, fixed_trans)
            g_rho = tc.zeros_like(rho)
            g_r2 = tc.zeros_like(r2)
            g_rot = tc.zeros_like(rot)
            g_trans = tc.zeros_like(translation)
            data_loss = tc.zeros((), device=device, dtype=dtype)

            for j, tej in enumerate(te):
                signal = rho * tc.exp(-tej * r2)
                decay = tc.exp(-tej * r2)
                pred = A(signal, affine=affine)
                if rician:
                    # sigma^2 * Rician NLL (Eq. 9, scaled as in Eq. 12) and its derivative with respect to the
                    # prediction: pred - y * I1(x) / I0(x), x = pred * y / sigma^2 (ratio of scaled Bessel functions)
                    xb = pred * y[:, j] / sigma2
                    residual = (pred - y[:, j] * tc.special.i1e(xb) / tc.special.i0e(xb)) * mask_float
                    data_loss += (rician_nll(pred, y[:, j], sigma, scaling=True, reduction='none')
                                  * mask_float).sum() / nmeasure
                else:
                    residual = (pred - y[:, j]) * mask_float
                    data_loss += 0.5 * residual.square().sum() / nmeasure
                back = A_T(residual, affine=affine) / nmeasure
                g_rho += decay * back
                g_r2 -= tej * signal * back

                if update_motion:
                    # motion parameters of the moving LR images (the first one is fixed)
                    d_rot, d_trans = dAdtheta(signal, affine[:, 1:, :])
                    g_rot += derivative_for_moving_stacks(d_rot, residual, nstack) / nmeasure
                    g_trans += derivative_for_moving_stacks(d_trans, residual, nstack) / nmeasure

        with tc.no_grad():
            # chain rule from the physical maps to the optimization variables
            g_xr = g_rho * rho_scale
            g_nu = g_r2 * r2_scale * tc.sigmoid(nu / omega)

        if tau_rho > 0 or tau_r2 > 0:      # evaluated at every iteration (reported cost), gradients used if update_maps
            with tc.enable_grad():
                rho_t, r2_t = maps_from_vars(xr, nu)
                reg_loss = tv_loss(rho_t, r2_t)
                g_xr_tv, g_nu_tv = tc.autograd.grad(reg_loss, [xr, nu], allow_unused=True)
            reg_loss = reg_loss.detach()
            if g_xr_tv is not None:
                g_xr += g_xr_tv
            if g_nu_tv is not None:
                g_nu += g_nu_tv
        else:
            reg_loss = tc.zeros_like(data_loss)

        with tc.no_grad():
            if update_maps:
                xr.grad = g_xr
                nu.grad = g_nu
            if update_motion:
                rot.grad = g_rot
                translation.grad = g_trans

        if update_maps:
            optimizer_maps.step()
        if update_motion:
            optimizer_motion.step()
        with tc.no_grad():
            # maps fixed outside the brain mask (R2 > 0 is guaranteed by the softplus, as in the MAP estimation)
            xr.mul_(hr_mask)
            nu.masked_fill_(~hr_mask, float(nu_out))
        loss = float((data_loss + reg_loss).item())
        history.append((float(data_loss.item()), float(reg_loss.item())))
        if not np.isfinite(loss):
            raise FloatingPointError(f'Non-finite loss at iteration {step}')
        if (step + 1) % args.log_every == 0 or step == 0 or step == args.steps - 1:
            print(f'iter {step+1:4d}/{args.steps} [{"maps" if update_maps else ""}'
                  f'{"+" if update_maps and update_motion else ""}{"motion" if update_motion else ""}]  '
                  f'data={history[-1][0]:.7g}  '
                  f'reg={history[-1][1]:.7g}  total={loss:.7g}', flush=True)

    with tc.no_grad():
        final_affine = make_affine(rot, translation, fixed_rot, fixed_trans).cpu().numpy()
        rho, r2 = maps_from_vars(xr, nu)
        rho_np = rho.detach().cpu().numpy()
        r2_np = r2.detach().cpu().numpy()
        t2_ms = np.divide(1000.0, r2_np, out=np.zeros_like(r2_np), where=r2_np > 0)
        t2_ms[~hr_mask.cpu().numpy()] = 0

    np.savez_compressed(os.path.join(args.output, 'registration_results.npz'),
                        affine_parameters=final_affine, echo_indices=np.asarray(ids),
                        te_ms=all_te_ms, rho=rho_np, r2_s_inverse=r2_np,
                        t2_ms=t2_ms, losses=np.asarray(history),
                        hr_dim=np.asarray(hr_dim), hr_res=np.asarray(hr_res),
                        intensity_normalization_factor=norm_factor)
    # auxiliary HR maps, for inspection only (T_r2w: voxel-to-world transform of the HR grid)
    write_nifti(rho_np, T_r2w, os.path.join(args.output, 'rho_hr.nii.gz'))
    write_nifti(t2_ms, T_r2w, os.path.join(args.output, 't2_hr_ms.nii.gz'))

    # registered LR images: same (normalized) data, voxel-to-world transform
    # updated with the estimated motion
    if not args.no_export_lr:
        lr_np = lr_images.cpu().numpy()
        for a in range(nstack):
            r2r = cayley_to_rotation_matrix(final_affine[0, a], final_affine[1, a],
                                        np.asarray(hr_dim))
            si2w = T_r2w @ r2r @ T_s2r
            original = os.path.basename(filenames[a])
            write_nifti(np.moveaxis(lr_np[a], 0, -1), si2w,
                           os.path.join(args.output, 'mc_' + original))
    print('Results written to:', args.output)


if __name__ == '__main__':
    run(parse_args())
