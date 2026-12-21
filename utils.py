# -*- coding: utf-8 -*-
"""Utilities of T2-SPRING (T2 Slice-resolved extended Phase-graph super-Resolution reconstruction for
Improved relaxometry mappiNG), Nicastro et al.

Copyright (c) imec-Vision Lab, University of Antwerp.
This program is free software: you can redistribute it and/or modify it under the terms of the GNU General
Public License as published by the Free Software Foundation, version 3. It is distributed in the hope that
it will be useful, but WITHOUT ANY WARRANTY; see the LICENSE file.

Sections:
    1. Paths (paths.json)
    2. Symbolic EPG: refocusing matrix Gamma (sympy)
    3. Cubic convolution kernel
    4. Downsampling affine transform
    5. ImWIP warping in PyTorch (imwip_torch)
    6. Data I/O, geometry and BrainWeb phantom
    7. Super-resolution operators, regularisation, SLR slice profiles
    8. SEPG model, dictionary-based initialisation and MAP reconstruction
    9. Result loading and figures
"""

import json
import os
import pickle
import re
from matplotlib.colors import ListedColormap
from matplotlib.colors import LogNorm
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator
from scipy import ndimage as ndi
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, gaussian_filter, label
from skimage.filters import threshold_otsu
from sympy import diag, sin, cos, Matrix, symbols, zeros, lambdify
from tqdm import tqdm
import imwip
import matplotlib as mpl
import matplotlib.pyplot as plt
import nibabel as nib
import numba
import numpy as np
import pulpy as pp
import pulpy.rf as rf
import skimage.morphology
import skimage.transform
import torch as tc
import torchmin
import cmcrameri.cm as cmc


# ====================================================================================================
# 1. Paths (paths.json)
# ====================================================================================================

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
PATHS_FILE = os.path.join(REPO_DIR, 'paths.json')

# Demo mode (test.py): environment variable T2SPRING_DEMO=1. Every script then runs with reduced settings (coarse
# dictionary, two Monte Carlo realizations, a few iterations) and writes to <results_dir>/demo, so that the results
# of the full runs are not touched. The cache (refocusing matrices) and the ground truth are shared, as they do
# not depend on these settings; the demo dictionary has its own file name.
DEMO = os.environ.get('T2SPRING_DEMO', '0') == '1'

_REQUIRED = ('brainweb_dir', 'invivo_dir', 'results_dir')
_cache = None


NORMALIZATION_FILE = 'normalization.json'     # written by normalize_image_range.py in normalized_images_dir


def read_normalization(folder=None):
    """Scaling factor, sigma and SNR saved by normalize_image_range.py (default folder: normalized_images_dir)."""
    folder = folder or get_paths()['invivo'].get('normalized_images_dir')
    path = os.path.join(folder or '', NORMALIZATION_FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(f'{path} not found: run normalize_image_range.py first (or set sigma explicitly)')
    with open(path) as fh:
        return json.load(fh)


def read_sigma(folder=None):
    """Noise standard deviation sigma of the normalized images, from normalization.json."""
    info = read_normalization(folder)
    if info.get('sigma') is None:
        raise ValueError('normalization.json has no sigma: run normalize_image_range.py with --mppca or --sigma')
    return float(info['sigma'])


def get_paths():
    """Absolute paths from paths.json.

    Required keys: brainweb_dir, invivo_dir, results_dir. Optional keys, with their defaults:
    cache_dir = <results_dir>/cache, gt_dir = <results_dir>/gt, figures_dir = <results_dir>/figures.
    The entries of "invivo" are relative to invivo_dir and returned as absolute paths.
    Output folders (results_dir, cache_dir, gt_dir, figures_dir) are created if missing."""
    global _cache
    if _cache is not None:
        return _cache
    if not os.path.isfile(PATHS_FILE):
        raise FileNotFoundError(f'{PATHS_FILE} not found: create it as described in the README (Paths).')
    with open(PATHS_FILE) as fh:
        cfg = json.load(fh)
    missing = [k for k in _REQUIRED if not cfg.get(k)]
    if missing:
        raise KeyError(f'{PATHS_FILE}: missing {", ".join(missing)} (see README, Paths)')

    full = lambda p: os.path.abspath(os.path.expanduser(p))
    paths = {k: full(cfg[k]) for k in _REQUIRED}
    for key, sub in (('cache_dir', 'cache'), ('gt_dir', 'gt'), ('figures_dir', 'figures')):
        paths[key] = full(cfg[key]) if cfg.get(key) else os.path.join(paths['results_dir'], sub)
    paths['invivo'] = {k: os.path.join(paths['invivo_dir'], v) for k, v in cfg.get('invivo', {}).items()}
    if DEMO:
        # all outputs in <results_dir>/demo; cache_dir and gt_dir are shared with the full runs
        paths['results_dir'] = os.path.join(paths['results_dir'], 'demo')
        paths['figures_dir'] = os.path.join(paths['results_dir'], 'figures')
        paths['invivo']['registration_output_dir'] = os.path.join(paths['results_dir'], 'registration')
        paths['invivo']['normalized_images_dir'] = os.path.join(paths['results_dir'], 'normalized')
    for key in ('results_dir', 'cache_dir', 'gt_dir', 'figures_dir'):
        os.makedirs(paths[key], exist_ok=True)
    _cache = paths
    return paths


def require(path, key):
    """Return path if it exists, otherwise raise an error pointing to the paths.json key that sets it."""
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found: check "{key}" in {PATHS_FILE} (see README, Paths).')
    return path


def parse_realizations(tokens):
    """Realization numbers from command-line tokens: '10-20' -> 10, 11, ..., 20 (end included); single numbers
    and comma-separated lists are also accepted and can be mixed (e.g. 10-20 25 30-32). Sorted, no duplicates."""
    nums = []
    for tok in tokens:
        for part in str(tok).split(','):
            part = part.strip()
            if not part:
                continue
            if '-' in part:
                a, b = (int(x) for x in part.split('-', 1))
                if b < a:
                    raise ValueError(f'--exp_nums: range {part} ends before it starts')
                nums.extend(range(a, b + 1))
            else:
                nums.append(int(part))
    return sorted(set(nums))


# Result folders, the same for the simulations and the in-vivo data:
#   <results_dir>/<experiment>/tau_<tau>/<dataset>/<method>/   maps of one dataset and method
#   <results_dir>/<experiment>/tau_<tau>/                      statistics over the datasets
# experiment: 'simulations' or 'in_vivo'; dataset: 'realization_<j>' (simulations), 'test' or 'retest' (in vivo)
IN_VIVO_DATASETS = ('test', 'retest')


def results_folder(experiment, taus_pd, create=True):
    """<results_dir>/<experiment>/tau_<tau_rho> (created if missing, with create=True)."""
    folder = os.path.join(get_paths()['results_dir'], experiment, f'tau_{taus_pd:g}')
    if create:
        os.makedirs(folder, exist_ok=True)
    return folder


def method_folder(experiment, taus_pd, dataset, method, create=True):
    """<results_dir>/<experiment>/tau_<tau_rho>/<dataset>/<method> (created if missing, with create=True)."""
    folder = os.path.join(results_folder(experiment, taus_pd, create=False), dataset, method)
    if create:
        os.makedirs(folder, exist_ok=True)
    return folder


def figures_folder(experiment):
    """<figures_dir>/<experiment>, created if missing."""
    folder = os.path.join(get_paths()['figures_dir'], experiment)
    os.makedirs(folder, exist_ok=True)
    return folder


# ====================================================================================================
# 2. Symbolic EPG: refocusing matrix Gamma (sympy)
# ====================================================================================================

def epg_relax(E, X, E1=1):
    EX = E @ X
    EX[2, 0] += 1 - E1  
    return EX

def epg_shift(X):
    m = X.shape[0]
    n = X.shape[1]
    SX = zeros(m, n + 1)
    SX[0, 1:] = X[0, :]
    if n > 1:
        SX[1, :n-1] = X[1, 1:]
    SX[2, :n] = X[2, :]
    SX[0, 0] = SX[1, 0]
    return SX

def epg_rotate(T_ref, X):
    TX = T_ref @ X
    return TX

def epg_echo_interval(X, E, T_ref, E1=1):
    X = epg_shift(X)
    X = epg_relax(E, X, E1=E1)
    X = epg_rotate(T_ref, X)
    X = epg_shift(X)
    X = epg_relax(E, X, E1=E1)
    return X

def refocusing_matrix_function(numEchoes):
    '''
    Assumptions:
    E2 = z
    E1 = 1 (T1 relaxation neglected)
    '''

    E1 = 1. * np.ones((1,1))
    path = os.path.join(get_paths()['cache_dir'], f'Gamma_numEchoes{numEchoes}_realCPMG1.pickle')
    
    a = symbols('a', real=True, positive=True)

    if os.path.exists(path):
        with open(path, 'rb') as inf:    
           Gamma = pickle.loads(inf.read())
    
    else:
        print('Creating Gamma generative function. This may take a while but it must be done just once...')
        z = symbols('z', real=True, positive=True)
        Ty_M0 = Matrix([1., 1., 0.])

        Tx = lambda alpha : Matrix(
            ((cos(alpha / 2.) ** 2., sin(alpha / 2.) ** 2., sin(1. * alpha)),
            (sin(alpha / 2.) ** 2., cos(alpha / 2.) ** 2., -sin(1. * alpha)), 
            (-1. / 2. * sin(1. * alpha), 1. / 2. * sin(1. * alpha), cos(1. * alpha))))

        E = diag(z, z, E1) #z=E2
        T_ref = Tx(a)

        # step 1
        Gamma = zeros(numEchoes, numEchoes)
        y = zeros(numEchoes, 1)
        X = epg_echo_interval(Ty_M0, E, T_ref, E1=E1).expand()

        y[0] = X[0, 0].collect(z)
        Gamma[0,0] = y[0].coeff(z, 2)
        
        for ne in range(1, numEchoes):
            X = epg_echo_interval(X, E, T_ref, E1=E1).expand()
            y[ne] = X[0, 0].collect(z)
            numCoeff = ne + 1
            for nc in range(0, numCoeff):
                Gamma[ne,nc] = y[ne].coeff(z, 2*(nc + 1))
                    
        with open(path, 'wb') as outf:
            outf.write(pickle.dumps(Gamma))
    
    f = lambdify(a, Gamma)
    return f


# ====================================================================================================
# 3. Cubic convolution kernel
# ====================================================================================================

def cubic_convolution_kernel(ds=0.1, a=-1/2):
    # ds: sampling step of the convolutional kernel
    # Author: Mateo
    
    """
    Cubic convolution kernel.
    """
    
    s = np.arange(-3,3+ds,ds)
    
    us = np.zeros(s.size)
    for m in range(s.size):
        abss = np.abs(s[m])
        if abss > 2:
            continue
        elif 1 < abss <= 2:
            us[m] = a * abss ** 3 - 5 * a * abss ** 2 + 8 * a * abss - 4 * a
        else:
            us[m] = (a + 2) * abss ** 3 - (a + 3) * abss ** 2 + 1

    return us, s


# ====================================================================================================
# 4. Downsampling affine transform
# ====================================================================================================

def build_downsampling_affine_transform(hr_res, lr_res):
    
    nDim = hr_res.size
    scaling_vector = hr_res / lr_res
    S = np.diag([*scaling_vector,1])
    
    T_plus_shift = np.diag(np.ones(nDim+1))
    T_plus_shift[:nDim,nDim] = 0.5
    
    T_minus_shift = np.linalg.inv(T_plus_shift)
    T_r2s = T_minus_shift @ S @ T_plus_shift
    T_s2r = np.linalg.inv(T_r2s)
    return T_s2r


# ====================================================================================================
# 5. ImWIP warping in PyTorch (imwip_torch)
# ====================================================================================================
# 
# This file is part of the imwip_torch distribution (https://github.com/snipdome/imwip_torch).
# Copyright (c) 2022-2023 imec-Vision Lab, University of Antwerp.
# 
# This program is free software: you can redistribute it and/or modify  
# it under the terms of the GNU General Public License as published by  
# the Free Software Foundation, version 3.
#
# This program is distributed in the hope that it will be useful, but 
# WITHOUT ANY WARRANTY; without even the implied warranty of 
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU 
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License 
# along with this program. If not, see <http://www.gnu.org/licenses/>.
#
# Author: Domenico Iuso
# Date: 29/11/2023

def cuda_index(device):
    """Index of a CUDA device given as 'cuda', 'cuda:N' or torch.device ('cuda' alone -> current device)."""
    device = tc.device(device)
    if device.type != 'cuda':
        raise ValueError(f'ImWIP warping needs a CUDA device, got {device}')
    return device.index if device.index is not None else tc.cuda.current_device()


def cayley_to_affine(cay, dtype=tc.float32):
    # Q: rotation matrix
    # A: skew-symmetric matrix (A.T = -A)
    # notation from https://en.wikipedia.org/wiki/Cayley_transform
    
    A = tc.zeros((3,3), dtype=dtype, device=cay.device)
    A[0,1] = cay[0]
    A[0,2] = cay[1]
    A[1,2] = cay[2]
    
    A = A - A.T
    I = tc.eye(3, dtype=tc.float32, device=cay.device)
    Q = (I-A) @ tc.linalg.inv(I+A)
    
    return Q

class AffineWarp3D(tc.autograd.Function):
    @staticmethod
    def forward(ctx, image, cay_rot, b, hrDim, device, centered, dtype, adjoint):
        
        ii = image.detach().contiguous()
        bb = b.detach().contiguous()
        rr = cay_rot.detach().contiguous()
        AA = cayley_to_affine(rr, dtype=dtype)
        if centered:
            center = tc.tensor(((hrDim[0] - 1.)/2., (hrDim[1] - 1.)/2., (hrDim[2] - 1.)/2.), dtype=dtype, device=device) 
            bb = center - AA @ center + bb
        else:
            center = None
        ctx.A, ctx.b, ctx.image, ctx.cayley, ctx.center, ctx.centered = AA, bb, ii, rr, center, centered
        ctx.A = ctx.A.type(tc.float32)
        ctx.b = ctx.b.type(tc.float32)
        ctx.image_requires_grad = image.requires_grad
        ctx.rot_requires_grad = cay_rot.requires_grad
        ctx.device = device
        ctx.hrDim = hrDim
        ctx.dtype= dtype
        ctx.adjoint = adjoint
        
        numba.cuda.select_device(cuda_index(device))
        AA = numba.cuda.as_cuda_array(ctx.A)
        bb = numba.cuda.as_cuda_array(ctx.b)
        ii = numba.cuda.as_cuda_array(ctx.image)
        with tc.no_grad():
            output = tc.zeros(image.shape, device=device, dtype=tc.float32, requires_grad=False).contiguous()
            out = numba.cuda.as_cuda_array(output)
            
            if not adjoint:
                imwip.affine_warp(ii, AA, bb, backend='numba', out=out)
            else:
                imwip.adjoint_affine_warp(ii, AA, bb, backend='numba', out=out)

            output.requires_grad = image.requires_grad

        return output.type(dtype)
        
    @staticmethod
    def backward(ctx, grad_output):
        dtype = ctx.dtype
        
        numba.cuda.select_device(cuda_index(ctx.device))
        AA = numba.cuda.as_cuda_array(ctx.A.type(tc.float32))
        bb = numba.cuda.as_cuda_array(ctx.b.type(tc.float32))
        ii = numba.cuda.as_cuda_array(ctx.image)
        
        with tc.no_grad():
            if ctx.image_requires_grad == True:
                image_grad = tc.zeros(grad_output.shape, device=ctx.device, dtype=tc.float32, requires_grad=False).contiguous()
                im_grad = numba.cuda.as_cuda_array(image_grad)
                
                if not ctx.adjoint:
                    imwip.adjoint_affine_warp(grad_output, AA, bb, backend='numba', out=im_grad)
                else:
                    imwip.affine_warp(grad_output, AA, bb, backend='numba', out=im_grad)
                
                image_grad = image_grad.type(dtype)
            else:
                image_grad = None
            
            if ctx.rot_requires_grad == True:
                                
                dfdx = tc.zeros(ii.shape, device=ctx.device, requires_grad=False, dtype=tc.float32).contiguous()
                dfdy = tc.zeros(ii.shape, device=ctx.device, requires_grad=False, dtype=tc.float32).contiguous()
                dfdz = tc.zeros(ii.shape, device=ctx.device, requires_grad=False, dtype=tc.float32).contiguous()

                diff_x = numba.cuda.as_cuda_array(dfdx)
                diff_y = numba.cuda.as_cuda_array(dfdy)
                diff_z = numba.cuda.as_cuda_array(dfdz)
                
                diff_x, diff_y, diff_z = imwip.diff_affine_warp(
                    ii,
                    AA,
                    bb,
                    backend='numba',
                    diff_x=diff_x,
                    diff_y=diff_y,
                    diff_z=diff_z
                )

                bb_grad = tc.stack([dfdx.ravel(), dfdy.ravel(), dfdz.ravel()]).T.type(dtype)
                bb_grad = grad_output.ravel()[:, None].T @ bb_grad

                co_x, co_y, co_z = tc.meshgrid(
                    tc.arange(ctx.hrDim[0], dtype=dtype, device=ctx.device),
                    tc.arange(ctx.hrDim[1], dtype=dtype, device=ctx.device),
                    tc.arange(ctx.hrDim[2], dtype=dtype, device=ctx.device),
                    indexing="ij")
                
                u, v, w = ctx.cayley

                P = tc.tensor([
                    [ 0,  u, v],
                    [-u,  0, w],
                    [-v, -w, 0]
                ], dtype=dtype, device=ctx.device)

                dP_du = tc.tensor([
                    [ 0, 1, 0],
                    [-1, 0, 0],
                    [ 0, 0, 0]
                ], dtype=dtype, device=ctx.device)
                
                dP_dv = tc.tensor([
                    [ 0, 0, 1],
                    [ 0, 0, 0],
                    [-1, 0, 0]
                ], dtype=dtype, device=ctx.device)
                
                dP_dw = tc.tensor([
                    [0,  0, 0],
                    [0,  0, 1],
                    [0, -1, 0]
                ], dtype=dtype, device=ctx.device)

                I = tc.eye(3, dtype=dtype, device=ctx.device)
                IPinv = tc.linalg.inv(I + P)

                # derivatives of (I + P)^-1
                dIPinv_du = -IPinv @ dP_du @ IPinv
                dIPinv_dv = -IPinv @ dP_dv @ IPinv
                dIPinv_dw = -IPinv @ dP_dw @ IPinv

                # derivatives of A = (I - P)(I + P)^-1
                dA_du = (I - P) @ dIPinv_du - dP_du @ IPinv
                dA_dv = (I - P) @ dIPinv_dv - dP_dv @ IPinv
                dA_dw = (I - P) @ dIPinv_dw - dP_dw @ IPinv
                
                co = tc.stack([co_x.ravel(), co_y.ravel(), co_z.ravel()])

                du = dA_du @ co
                dv = dA_dv @ co
                dw = dA_dw @ co
                
                if ctx.centered:
                    center = ctx.center.reshape((3, 1))
                    du -= dA_du @ center
                    dv -= dA_dv @ center
                    dw -= dA_dw @ center
                
                dfdx = dfdx.ravel()
                dfdy = dfdy.ravel()
                dfdz = dfdz.ravel()
                diff_u = dfdx*du[0] + dfdy*du[1] + dfdz*du[2]
                diff_v = dfdx*dv[0] + dfdy*dv[1] + dfdz*dv[2]
                diff_w = dfdx*dw[0] + dfdy*dw[1] + dfdz*dw[2]
                rot_grad = tc.stack([diff_u, diff_v, diff_w]).T.type(dtype)
                rot_grad =  grad_output.ravel()[:, None].T @ rot_grad
            else:
                rot_grad = None
                bb_grad = None

        return image_grad, rot_grad, bb_grad, None, None, None, None, None


# ====================================================================================================
# 6. Data I/O, geometry and BrainWeb phantom
# ====================================================================================================

# ---- reading and saving NIfTI files -------------------------------------------------------------------------

def write_nifti(x_estim, T_im2w, reconname):
    x_img_nif = nib.Nifti1Image(x_estim, T_im2w)
    nib.save(x_img_nif, reconname)  
        
def hr_grid_from_lr(lr_dim, lr_res, T_si2w, factor, refimage=0):
    hr_res = np.array((lr_res[0], lr_res[1], lr_res[2] / factor))
    hr_dim = (lr_dim[0], lr_dim[1], int(np.ceil(lr_dim[2] * factor)))
    T_s2r = build_downsampling_affine_transform(hr_res, lr_res)
    T_r02w = T_si2w[refimage] @ np.linalg.inv(T_s2r) 
    
    return np.array(hr_dim), hr_res, T_r02w, T_s2r

def load_lr_images(imagespath, dtype=np.float32):

    nifti_files = sorted([f for f in os.listdir(imagespath) if f.endswith('.nii') or f.endswith('.nii.gz')])
    N = len(nifti_files)
    
    # Load each NIfTI image in the folder into a list
    lr_img = []
    T_si2w = []
    for n in np.arange(N):
        nifti_file = nifti_files[n]
        nifti_path = os.path.join(imagespath, nifti_file)
        lr_data = read_nifti(nifti_path) #data, dim, vox, v2w
        lr_img.append(lr_data[0].astype(dtype))
        T_si2w.append(lr_data[3].astype(dtype))
        if n == 0:
            lr_dim = tuple(lr_data[1].astype(int))
            lr_res = lr_data[2]
    lr_img = np.stack(lr_img)    
    
    factor = lr_res[-1]/lr_res[0]

    return lr_img, lr_dim, lr_res, T_si2w, factor, nifti_files

def read_nifti(filename, export_all=True, dtype=np.float64):
    # Ben Jeurissen
    image_nib = nib.load(filename)
    # Read data, image dimensions, voxel size, affine voxel-to-world transformation from file
    data = image_nib.get_fdata().astype(dtype)
    dim = image_nib.header['dim'][1:4].astype(int)
    vox = image_nib.header['pixdim'][1:4].astype(dtype)
    v2w = image_nib.affine.astype(dtype)
    if np.linalg.det(v2w) < 0:
        print('warning negative determinant')
        voxel_origin=(dim-1)/2
        A = np.eye(4)
        A[0,3] = voxel_origin[0]
        A[1,3] = voxel_origin[1]
        A[2,3] = voxel_origin[2]
        data = np.flip(data, 0)
        v2w = v2w @ A @ np.diag([-1, 1, 1, 1]) @ np.linalg.inv(A)
    
    if export_all:
        return data, dim, vox, v2w
    else:
        return data

def lr_to_hr_transform(hrv2w, lrv2w, hr_dim, centered=False, dtype=np.float64): 
    # New version
    
    hrvox = np.linalg.norm(hrv2w[:3,:3],axis=0)
    lrvox = np.linalg.norm(lrv2w[:3,:3],axis=0)
    scaling = lrvox/hrvox
    
    # Calculate the affine transf. matrix to warp the hr_template to the (virtual) hr space of the i-th lr image
    
    S = np.array([[scaling[0], 0,          0,          0],
                  [0,          scaling[1], 0,          0],
                  [0,          0,          scaling[2], 0],
                  [0,          0,          0,          1]], dtype=dtype)
    
    shift_semivox = np.array([[1, 0, 0, 0.5],
                              [0, 1, 0, 0.5],
                              [0, 0, 1, 0.5],
                              [0, 0, 0,   1]], dtype=dtype)
    
    T_lri2hri = np.linalg.inv(shift_semivox) @ S @ shift_semivox # upsampling (from lr space of i-th image to the virtual hr space of the i-th image) affine transformation 
    T_hrt2w = hrv2w # hr template to world affine transformation
    T_lri2w = lrv2w # from the lr space of the i-th image to world affine transformation
    T_hrt2hri = T_lri2hri @ np.linalg.inv(T_lri2w) @ T_hrt2w # combining affine transformations (from right to left)
    # finally, take in account that imwip applies the -inverse- affine transform. hence, if you want warp from tbe hr template hr space of the i-th image, you must provide its inverse
    T_hri2hrt = np.linalg.inv(T_hrt2hri).astype(dtype)
    
    # the transformation above can be directly applied using centered=False. Otherwise:
    if centered == True:
        
        center_grid = (hr_dim/2.0 - 0.5).astype(dtype) # as defined in the function 'AffineWarpingOperator3D' in line 393 of 'operators_affine.py' in 'imwip'
        T_hri2hrt[:3, 3] = T_hri2hrt[:3,3] + T_hri2hrt[:3,:3] @ center_grid - center_grid
        
    
    return T_hri2hrt

def brainweb_quantitative_maps(targetRES, dtype=np.float32, order=3):
    """BrainWeb phantom resampled to resolution targetRES (mm): PD map, R2 map (1/ms) and tissue masks
    (0 WM, 1 GM, 2 brain+skull, 3 brain, 4 GM+WM, 5 CSF)."""

    PD_MIN = 1e-5   # floor of the PD map after resampling
    R2_MIN = 1e-7   # floor of the R2 map after resampling (1/ms)

    directory = require(get_paths()['brainweb_dir'], 'brainweb_dir')
    # BrainWeb anatomical model of subject 04 (tissue labels 0-11), as in the article
    matching_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.mnc') and file.startswith('subject04'):
                matching_files.append(os.path.join(root, file))
    if not matching_files:
        raise FileNotFoundError(f'no subject04*.mnc file in {directory} (brainweb_dir in paths.json, see README)')

    data = nib.load(sorted(matching_files)[0]).get_fdata()
    data = np.transpose(data, axes=(2, 1, 0))
    data = data[:360, 14:, :360] #phantomVOXadjustment: [362, 434, 362] -> [360, 420, 360]

    phantomVOX = np.array(data.shape)
    phantomRES = np.array((0.5, 0.5, 0.5))
    targetVOX = np.ceil(phantomVOX * phantomRES / targetRES)

    # brain masks: start as booleans
    BrainMask = [
        (data == 3),                                # 0 WM
        (data == 2),                                # 1 GM
        (data != 0),                                # 2 BK (brain+skull)
        ((data == 1) | (data == 2) | (data == 3)),  # 3 BRAIN
        ((data == 2) | (data == 3)),                # 4 Q (GM+WM)
        (data == 1),                                # 5 CSF
    ]

    # resize with NN and cast to bool
    BrainMask = [
        skimage.transform.resize(m.astype(np.uint8), targetVOX, order=0, preserve_range=True, anti_aliasing=False).astype(bool)
        for m in BrainMask
    ]

    # morphology on booleans
    BrainMask = [binary_erosion(m) for m in BrainMask]
    BrainMask = [skimage.morphology.remove_small_objects(m) for m in BrainMask]
    BrainMask = [binary_dilation(m) for m in BrainMask]

    # keep largest connected component for BrainMask[3], then fill holes
    labeled, _ = label(BrainMask[3])
    counts = np.bincount(labeled.ravel())
    if counts.size > 1:
        largest = counts[1:].argmax() + 1
        BrainMask[3] = (labeled == largest)
    else:
        raise ValueError("No valid largest component found.")
    BrainMask[3] = binary_fill_holes(BrainMask[3])
    BrainMask = tuple(BrainMask)

    # relaxation values of the BrainWeb tissues at 3T
    BrainwebPD = np.zeros(data.shape)
    BrainwebPD[data == 0] = 0  # Air
    BrainwebPD[data == 1] = 1  # CSF
    BrainwebPD[data == 2] = 0.85  # GM
    BrainwebPD[data == 3] = 0.65  # WM
    BrainwebPD[data == 4] = 0.9  # Fat
    BrainwebPD[data == 5] = 0.7  # Muscle
    BrainwebPD[data == 6] = 0.7  # Skin
    BrainwebPD[data == 7] = 0.9  # Skull
    BrainwebPD[data == 8] = 1  # Vessels
    BrainwebPD[data == 9] = 0.7  # Connective tissue
    BrainwebPD[data == 10] = 0.7  # Dura
    BrainwebPD[data == 11] = 0.8  # Marrow

    PDmap = skimage.transform.resize(BrainwebPD, targetVOX, order=order)
    PDmap[PDmap < PD_MIN] = PD_MIN

    BrainwebT2 = np.zeros(data.shape)
    BrainwebT2[data == 1] = 2.000  # CSF
    BrainwebT2[data == 2] = 0.083  # GM
    BrainwebT2[data == 3] = 0.075  # WM
    BrainwebT2[data == 4] = 0.070  # Fat
    BrainwebT2[data == 5] = 0.050  # Muscle
    BrainwebT2[data == 6] = 0.050  # Skin
    BrainwebT2[data == 7] = 0.030  # Skull
    BrainwebT2[data == 8] = 0.275  # Vessels
    BrainwebT2[data == 9] = 0.080  # Connective tissue
    BrainwebT2[data == 10] = 0.070  # Dura
    BrainwebT2[data == 11] = 0.050  # Marrow
    BrainwebT2 = 1000 * BrainwebT2  # s -> ms

    BrainwebR2 = np.zeros(data.shape)
    BrainwebR2[data != 0] = 1. / BrainwebT2[data != 0]

    R2map = skimage.transform.resize(BrainwebR2, targetVOX, order=order)
    R2map[R2map < R2_MIN] = R2_MIN

    return PDmap.astype(dtype), R2map.astype(dtype), BrainMask

# ---- rigid motion: Cayley parameters and rotation matrices ----------------------------------------------------


def affine_to_motion_parameters(T_ri2r):
    
    N = len(T_ri2r)
    rot_list = []
    trans_list = []
    
    for i in np.arange(N):
        
        #find rotation parameters
        R_i = T_ri2r[i][:3,:3]
        
        rot_list.append(rotation_matrix_to_cayley(R_i))

        #find translation parameters
        trans_i = T_ri2r[i][:3,-1]
        trans_list.append(trans_i)    
    
    return rot_list, trans_list


def euler_to_rotation_matrix(rotation):

    rot_i = np.array([[1,                    0,                   0],
                      [0,  np.cos(rotation[0]), np.sin(rotation[0])],
                      [0, -np.sin(rotation[0]), np.cos(rotation[0])]])
    
    rot_j = np.array([[ np.cos(rotation[1]), 0, np.sin(rotation[1])],
                      [                   0, 1,                   0],
                      [-np.sin(rotation[1]), 0, np.cos(rotation[1])]])
    
    rot_k = np.array([[ np.cos(rotation[2]), np.sin(rotation[2]), 0],
                      [-np.sin(rotation[2]), np.cos(rotation[2]), 0],
                      [                   0,                   0, 1]])

    rot_ijk = rot_k @ (rot_j @ rot_i)
    
    return rot_ijk


def rotation_matrix_to_cayley(Q):
    # Q: rotation matrix
    # A: skew-symmetric matrix (A.T = -A)
    # notation from https://en.wikipedia.org/wiki/Cayley_transform
    I = np.eye(3)
    A = (I-Q) @ np.linalg.inv(I+Q)
    
    u = A[0,1]
    v = A[0,2]
    w = A[1,2]
    cay = np.array((u,v,w))

    return cay

def cayley_to_rotation_matrix(cay, b=None, hrDim=None, centered=False):
    # Q: rotation matrix
    # A: skew-symmetric matrix (A.T = -A)
    # notation from https://en.wikipedia.org/wiki/Cayley_transform
    
    u, v, w = cay

    A = np.zeros((3,3))
    A[0,1] = u
    A[0,2] = v
    A[1,2] = w
    
    A = A - A.T
    I = np.eye(3)
    Q = (I-A) @ np.linalg.inv(I+A)

    if b is not None:
        
        if centered == True:
            center = np.float32((hrDim - 1.)/2.)
            b = center - Q @ center + b
        
        # Vertically stack Q with a row of zeros
        Q_with_zeros = np.vstack((Q, [0., 0., 0.]))
        
        # Append 0 to b and convert to a column vector
        b_with_zero = np.append(b, 1)[:, np.newaxis]

        # Horizontally stack the resulting Q_with_zeros with the new column vector b_with_zero
        T = np.hstack((Q_with_zeros, b_with_zero))
        
        
        return T
    
    else:

        return Q


# ====================================================================================================
# 7. Super-resolution operators, regularisation, SLR slice profiles
# ====================================================================================================

# Utility functions

def smooth_binary_mask(mask):
    """Smooth a binary mask (Gaussian, sigma 2 voxels) and threshold it at 0.3."""
    mask = np.asarray(mask) > 0
    return gaussian_filter(mask.astype(np.float32), sigma=2.0) > 0.3


# Check mask shape compatibility (allow squeezing singleton dims)
def coerce_mask_shape(mask_arr, target_shape):
    m = np.array(mask_arr)
    # try to squeeze
    m = np.squeeze(m)
    if m.shape == target_shape:
        return m.astype(np.uint8)
    # try permuting if common transposes (Z,Y,X) -> (X,Y,Z)
    if m.ndim == 3 and m.shape[::-1] == target_shape:
        return np.transpose(m, (2,1,0)).astype(np.uint8)
    raise RuntimeError(f"Mask shape {m.shape} does not match recon shape {target_shape}. Please align the mask.")


def get_slices(volume, offset=20):

    if isinstance(offset, int):
        offset = [offset] * 3

    axial = np.rot90(volume[:, :, volume.shape[2] // 2 + offset[0]])
    coronal = np.rot90(volume[:, volume.shape[1] // 2 + offset[1]])
    sagittal = np.rot90(volume[volume.shape[0] // 2 + offset[2]])
    return [axial, coronal, sagittal]

def clean_brain_mask(mask: np.ndarray) -> np.ndarray:
    """Clean a 0/1 brain mask (2D or 3D): keep the largest connected component, fill holes, smooth
    (Gaussian, sigma 2 voxels, threshold 0.3) and erode by one voxel. Returns a uint8 mask."""
    m = mask.astype(np.uint8)

    # largest connected component
    labeled, num_features = label(m)
    if num_features > 0:
        component_sizes = np.bincount(labeled.ravel())
        component_sizes[0] = 0  # ignore background
        m = (labeled == component_sizes.argmax()).astype(np.uint8)

    # fill holes
    m = binary_fill_holes(m).astype(np.uint8)

    # smooth and threshold
    smoothed = gaussian_filter(m.astype(np.float32), sigma=2.0, mode="nearest")
    m = (smoothed >= 0.3).astype(np.uint8)

    # erosion (one voxel)
    m = binary_erosion(m, iterations=1).astype(np.uint8)

    return m


def crop_nan_volume(vol):
    """
    Crop a 3D volume by removing outer planes that are entirely NaN.
    Cropping is conservative: any voxel that is finite is preserved.

    vol: 3D numpy array (with NaNs outside visualization_mask)
    """
    pad = 2         # extra voxels kept around the content
    min_size = 8    # minimum size per dimension after cropping (otherwise the volume is not cropped)
    assert vol.ndim == 3, "Expected a 3D volume"

    finite = np.isfinite(vol)

    # If volume is entirely NaN, return unchanged
    if not finite.any():
        return vol

    # Axes: (Z, Y, X) or whatever your convention is — this works regardless
    idx = np.where(finite)

    z0, z1 = idx[0].min(), idx[0].max()
    y0, y1 = idx[1].min(), idx[1].max()
    x0, x1 = idx[2].min(), idx[2].max()

    # Apply padding and clamp
    z0 = max(0, z0 - pad)
    y0 = max(0, y0 - pad)
    x0 = max(0, x0 - pad)

    z1 = min(vol.shape[0] - 1, z1 + pad)
    y1 = min(vol.shape[1] - 1, y1 + pad)
    x1 = min(vol.shape[2] - 1, x1 + pad)

    # Safety: avoid over-cropping
    if (
        (z1 - z0 + 1) < min_size or
        (y1 - y0 + 1) < min_size or
        (x1 - x0 + 1) < min_size
    ):
        return vol

    return vol[z0:z1+1, y0:y1+1, x0:x1+1]


def color_log_remap(ori_cmap: np.ndarray, lo_lev: float, up_lev: float) -> np.ndarray:
    ori_cmap = np.asarray(ori_cmap, dtype=float)
    assert ori_cmap.ndim == 2 and ori_cmap.shape[1] == 3
    assert up_lev > 0
    assert up_lev > lo_lev

    map_len = ori_cmap.shape[0]
    e_inv = np.exp(-1.0)
    a_val = e_inv * up_lev
    m_val = max(a_val, lo_lev)

    b_val = (1.0 / map_len) + (1.0 if a_val >= lo_lev else 0.0) * ((a_val - lo_lev) / (2.0 * a_val - lo_lev))
    b_val += 1e-7

    log_cmap = np.zeros_like(ori_cmap)
    log_cmap[0] = ori_cmap[0]

    log_portion = 1.0 / (np.log(m_val) - np.log(up_lev))

    for g in range(2, map_len + 1):
        x = g * (up_lev - lo_lev) / map_len + lo_lev

        if x > m_val:
            f = map_len * ((np.log(m_val) - np.log(x)) * log_portion * (1.0 - b_val) + b_val)
        else:
            if (lo_lev < a_val) and (x > lo_lev):
                f = map_len * ((x - lo_lev) / (a_val - lo_lev) * (b_val - (1.0 / map_len))) + 1.0
            else:
                f = 0.0

            if x <= lo_lev:
                f = 1.0

        idx = min(map_len, 1 + int(np.floor(f))) - 1
        log_cmap[g - 1] = ori_cmap[idx]

    return log_cmap

def load_navia_colormap(
    apply_log: bool = False,
    lo_lev: float = 0.0,
    up_lev: float | None = None,
    name: str = "navia"
):
    """
    Navia color map (Scientific colour maps, Crameri, 2018; from the cmcrameri package), optionally with the
    logarithmic remapping recommended for T2 maps (Fuderer et al., 2025).

    Parameters
    ----------
    apply_log : bool
        Toggle for MATLAB-style log remapping
    lo_lev : float
        Lower display level (usually vmin)
    up_lev : float or None
        Upper display level (usually vmax). Required if apply_log=True
    name : str
        Base name for the colormap

    Returns
    -------
    matplotlib.colors.ListedColormap
    """
    navia = np.asarray(cmc.navia.colors, dtype=float)[:, :3]          # 256 x 3, values in [0, 1]

    if apply_log:
        if up_lev is None:
            raise ValueError("up_lev must be provided when apply_log=True")
        navia = color_log_remap(navia, lo_lev, up_lev)
        cmap_name = f"{name}_log"
    else:
        cmap_name = name

    return ListedColormap(navia, name=cmap_name)


def fill_internal_holes(mask: np.ndarray, connectivity: int = 1) -> np.ndarray:
    mask = mask.astype(bool)
    st = ndi.generate_binary_structure(mask.ndim, connectivity)

    inv = ~mask
    lab, n = ndi.label(inv, structure=st)
    if n == 0:
        return mask

    # collect labels touching the border => "outside background"
    border_slices = []
    for ax in range(mask.ndim):
        s0 = [slice(None)] * mask.ndim; s0[ax] = 0
        s1 = [slice(None)] * mask.ndim; s1[ax] = -1
        border_slices.extend([tuple(s0), tuple(s1)])

    outside_labels = np.unique(np.concatenate([lab[s].ravel() for s in border_slices]))
    outside = np.isin(lab, outside_labels)

    holes = inv & ~outside
    return mask | holes


def display_brain_mask(mask: np.ndarray) -> np.ndarray:
    """Largest connected component, closing of small leaks, hole filling, erosion by 5 voxels, hole filling."""
    erode_voxels = 5
    connectivity = 3
    seal_cracks_voxels = 2
    mask = mask.astype(bool)
    st = ndi.generate_binary_structure(mask.ndim, connectivity)

    # 1) keep largest CC
    lab, n = ndi.label(mask, structure=st)
    if n == 0:
        return mask
    counts = np.bincount(lab.ravel()); counts[0] = 0
    mask = (lab == counts.argmax())

    # seal tiny leaks so holes become enclosed
    if seal_cracks_voxels > 0:
        mask = ndi.binary_closing(mask, structure=st, iterations=seal_cracks_voxels)
        # re-keep largest CC (closing can create small islands)
        lab, n = ndi.label(mask, structure=st)
        counts = np.bincount(lab.ravel()); counts[0] = 0
        mask = (lab == counts.argmax())

    # 2) fill holes
    mask = fill_internal_holes(mask, connectivity=connectivity)

    # 3) erode
    if erode_voxels > 0:
        mask = ndi.binary_erosion(mask, structure=st, iterations=erode_voxels)

    # erosion can create new tiny cavities -> fill again
    mask = fill_internal_holes(mask, connectivity=connectivity)

    return mask

def save_map_nifti(parameter, T_r2w, savepath, override=False):
    """Save an HR map as NIfTI with voxel-to-world transform T_r2w (skipped if the file exists, unless override;
    nothing is saved when savepath is None, e.g. dictionary_estimation without savefolder)."""

    if savepath is None:
        return
    if not os.path.exists(savepath) or override:

        if isinstance(parameter, tc.Tensor):
            parameter = parameter.cpu().numpy()

        write_nifti(parameter, T_r2w, savepath)


def load_lr_dataset(imagespath, centered=False, dtype=np.float64, refimage=0, templatePath=None):

    lr_img, lr_dim, lr_res, T_si2w, factor, filenames = load_lr_images(imagespath, dtype)
    lr_img = lr_img.transpose((0,4,1,2,3))
    
    if templatePath is None:
        hr_dim, hr_res, T_r02w, T_s2r = hr_grid_from_lr(lr_dim, lr_res, T_si2w, factor, refimage)    
        template = None
    else:        
        template, hr_dim, hr_res, T_r02w = read_nifti(templatePath)
        T_s2r = build_downsampling_affine_transform(hr_res, lr_res)
        factor = hr_res[-1] / lr_res[-1] #update factor value from template
    N_angles = len(T_si2w)
    T_ri2r = []
    for n in np.arange(N_angles):
        T_ri2r_n = lr_to_hr_transform(T_r02w, T_si2w[n], hr_dim, centered, dtype=dtype)
        if np.linalg.det(T_ri2r_n) < 0:
            print('warning negative determinant')
        T_ri2r.append(T_ri2r_n)
    T_ri2r = np.stack(T_ri2r)
    
    return lr_img, T_ri2r, T_r02w, T_si2w, T_s2r, lr_dim, lr_res, factor, hr_dim, hr_res, template, filenames


def build_regularizers(taus, regType, device, regDim=3, TVtype='upwind', eps_TV=1e-10, dtype=tc.float32):
    """Weighted regularisation operators R = (R_PD, R_R2, R_x) for regType 'TV' or 'Lapl'.

    taus : (tau_PD, tau_R2, tau_x), the regularisation weights. For 'TV' each operator is scaled by tau;
           for 'Lapl' by sqrt(tau), so that the quadratic penalty is weighted by tau.
    regType None: no regularisation (returns None)."""

    if regType is None:
        return None

    regW = tc.tensor(taus, device=device, dtype=dtype)

    if regType == 'Lapl':
        lapl_layer = laplacian_layer(device, regDim=regDim, dtype=dtype)
        def L(x, w): return apply_laplacian_3d(x, lapl_layer, w)
        return (lambda x: L(x, regW[0].sqrt()), lambda x: L(x, regW[1].sqrt()), lambda x: L(x, regW[2].sqrt()))

    elif regType == 'TV':
        def T(x, w): return total_variation(x, w, eps=eps_TV, regDim=regDim, TVtype=TVtype)
        return (lambda x: T(x, regW[0]), lambda x: T(x, regW[1]), lambda x: T(x, regW[2]))

    else:
        raise ValueError(f"build_regularizers: regType must be 'TV', 'Lapl' or None, got {regType!r}")

def build_sr_operator(numEchoes, rotDist, numAngles, hrDim, lrDim, device, tb=2, discard_first_TE=False, lr_mask=None, centered=False, dtype=tc.float64):
    
    factor = hrDim[-1] / lrDim[-1]

    if discard_first_TE:
        numEchoes = numEchoes - 1

    if dtype is tc.float64:
        dtypen = np.float64    
    else:
        dtypen = np.float32
        
    dim = len(hrDim)    
        
    if dim != 3:
        raise ValueError('build_sr_operator: only 3D data are supported')

    def D(x): return apply_downsampling_3d(x, hrDim, lrDim, factor, device, adjoint=False)
    def DT(y): return apply_downsampling_3d(y, hrDim, lrDim, factor, device, adjoint=True)

    blur_layer = slice_profile_blur_layer(hrDim, factor, device, tb=tb, dtype=dtype)
    blur_layer_adjoint = slice_profile_blur_layer(hrDim, factor, device, tb=tb, dtype=dtype, adjoint=True)

    def B(x): return apply_blur_3d(x, blur_layer, hrDim)
    def BT(x): return apply_blur_3d(x, blur_layer_adjoint, hrDim)

    if isinstance(rotDist, str):

        if rotDist != 'unif':
            raise ValueError("build_sr_operator: rotDist must be 'unif' or a tensor of rigid-motion parameters")

        trans_init = tc.zeros((numAngles,3), dtype=dtype, device=device)

        # euler
        rot_init = np.zeros((numAngles,3), dtype=dtypen)
        rot_init[:, 0] = np.linspace(0, np.pi, numAngles, endpoint=False)

        # from euler to cayley
        cay_init = np.zeros((numAngles,3), dtype=dtypen)
        T_ri2r = []
        for na in np.arange(numAngles): 
            T_ri2r.append(euler_to_rotation_matrix(rot_init[na]))
            cay_init[na] = rotation_matrix_to_cayley(T_ri2r[na])

        T_ri2r = np.stack(T_ri2r)
        cay_init = tc.tensor(cay_init, dtype=dtype, device=device)
        cayley = tc.stack((cay_init, trans_init))

    else:
        cayley = rotDist        
        T_ri2r = None

    def M(x, cayley=cayley): return apply_warp_3d(x, numAngles, numEchoes, hrDim, device, cayley, centered=centered, dtype=dtype)
    def MT(x, cayley=cayley): return apply_warp_3d(x, numAngles, numEchoes, hrDim, device, cayley, centered=centered, dtype=dtype, adjoint=True)
    def I(x, cayley=cayley): return x

    def opx(y, cayley=cayley, lr_mask=lr_mask): 

        y = y.view((numAngles, numEchoes, *hrDim))
        y = M(y, cayley=cayley)
        y = B(y)
        y = D(y).view((numAngles, numEchoes, *lrDim))

        if lr_mask is not None:
            y = y * lr_mask

        return y

    def opxT(x, cayley=cayley, lr_mask=lr_mask): 

        if lr_mask is not None:
            x = x * lr_mask

        x = x.view(tuple((numAngles * numEchoes, *lrDim))) 
        x = DT(x)
        x = BT(x)
        x = MT(x, cayley=cayley).view((numAngles, numEchoes, *hrDim))

        return x


    if factor == 1:
        return I, I, None, None, None, None, None
    else:
        return opx, opxT, D, B, M, cayley, T_ri2r


def rician_nll(y, ytilde, sigma, scaling=True, reduction='sum'):
    sigmasq = sigma ** 2.
    x = y * ytilde / sigmasq
    tl = tc.log(tc.special.i0e(x)) + tc.abs(x)          # stable log I0
    if scaling:
        loss = (ytilde ** 2. + y ** 2.) / 2. - sigmasq * tl
    else:
        loss = (ytilde ** 2. + y ** 2.) / (2. * sigmasq) - tl
    return tc.sum(loss) if reduction == 'sum' else loss


# Same typography as the other article figures (Liberation Sans = Arial metrics)
FIG_FONT = 'DejaVu Sans'   # ships with matplotlib, available everywhere
ARTICLE_RC = {
    'font.family': FIG_FONT, 'mathtext.fontset': 'dejavusans',
    'font.size': 7.5, 'axes.labelsize': 7.5, 'axes.titlesize': 8,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 1.3,
    'pdf.fonttype': 42, 'svg.fonttype': 'none',
}
C_EX, C_SE = '#1f77b4', '#d62728'   # excitation / refocusing 
 
def plot_slr_profiles(z_mm, M_ex, M_se, alpha_ex, alpha_se, *,
                      slice_thickness_mm, slice_thickness_ratio, B1_inho=1.0,
                      savepath=None, width_in=7.16, height_in=2.4, dpi=600,
                      show=False):
    """Two-panel article figure: (a) slice profiles, (b) flip-angle profiles.
 
    The excitation slice (thickness Δz) is shaded; the refocusing slice
    (thickness ratio·Δz) is marked with dashed lines.
    """
    half_ex = slice_thickness_mm / 2
    half_se = slice_thickness_ratio * slice_thickness_mm / 2
    a_deg, b_deg = np.degrees(alpha_ex), np.degrees(alpha_se)
 
    with plt.rc_context(ARTICLE_RC):
        fig, (ax_m, ax_a) = plt.subplots(1, 2, figsize=(width_in, height_in), sharex=True,
                                         gridspec_kw=dict(wspace=0.28))
        for ax in (ax_m, ax_a):
            ax.axvspan(-half_ex, half_ex, color='0.92', lw=0, zorder=0)
            for s in (-half_se, half_se):
                ax.axvline(s, color='0.45', ls='--', lw=0.6, zorder=1)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_xlabel(r'$z$ [mm]')
            ax.set_xlim(z_mm[0], z_mm[-1])
 
        # (a) slice profiles
        ax_m.plot(z_mm, np.abs(M_ex), color=C_EX, label=r'Excitation, $|M_{xy}|$')
        ax_m.plot(z_mm, np.abs(M_se), color=C_SE, label=r'Refocusing, $|M_{\mathrm{SE}}|$')
        ax_m.set_ylabel('slice profile (normalized)')
        ax_m.set_ylim(0, 1.05)
        ax_m.yaxis.set_major_locator(MultipleLocator(0.25))
 
        # (b) flip-angle profiles
        ax_a.plot(z_mm, a_deg, color=C_EX, label=r'Excitation, $\alpha(z)$')
        ax_a.plot(z_mm, b_deg, color=C_SE, label=r'Refocusing, $\beta(z)$')
        for nominal in (90 * B1_inho, 180 * B1_inho):
            ax_a.axhline(nominal, color='0.6', ls=':', lw=0.6, zorder=1)
        ax_a.set_ylabel('flip angle [°]')
        ax_a.set_ylim(0, max(190, 1.05 * max(a_deg.max(), b_deg.max())))
        ax_a.yaxis.set_major_locator(MultipleLocator(45))
 
        # panel letters
        for ax, letter in ((ax_m, 'a'), (ax_a, 'b')):
            ax.text(-0.11, 1.03, f'({letter})', transform=ax.transAxes,
                    fontsize=8, fontweight='bold', va='bottom', ha='left')
 
        # one shared legend under the panels (same colours in both panels)
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=C_EX, label='Excitation'),
                   Line2D([], [], color=C_SE, label='Refocusing'),
                   Patch(color='0.92', label=r'Excitation slice ($\Delta z$)'),
                   Line2D([], [], color='0.45', ls='--', lw=0.6,
                          label=fr'Refocusing slice (${slice_thickness_ratio:g}\,\Delta z$)'),
                   Line2D([], [], color='0.6', ls=':', lw=0.6, label='Nominal flip angles')]
        fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False,
                   bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.5)
        fig.subplots_adjust(left=0.075, right=0.98, top=0.91, bottom=0.28)
 
        if savepath is not None:
            root = savepath.rsplit('.', 1)[0]
            fig.savefig(root + '.png', dpi=dpi)
            fig.savefig(root + '.pdf')
        if show:
            plt.show()
    return fig
 
 
def slr_flip_angle_profiles(tb=4.0,
                                      slice_thickness_mm=1.0,
                                      slice_thickness_ratio=1.2,
                                      npoints=None,
                                      ftype='ls',
                                      B1_inho=1.0,
                                      d1=0.01, d2=0.01,
                                      plot_profiles=False,
                                      savepath=None,
                                      return_M=False):
    """
    Flip-angle profiles of the SLR excitation (α) and refocusing (β) pulses.
 
    abrm(rf, x) uses a normalized constant gradient with sum(g) = 2π,
    hence x = TBW * (z / slice_thickness).
 
    plot_profiles : draw the two-panel article figure.
    savepath      : if given, save it as <savepath>.png (600 dpi) and .pdf.
    """
    xlim_mm = 1.0  # profiles sampled over [-1, 1] x the slice thickness (Appendix A1)
    if npoints is None:
        npoints = int(xlim_mm * 2e2) + 1  # 201 points
 
    tau = 3.84e-3  # s
    dt = 30e-6     # s
    N = int(np.round(tau / dt))
 
    slice_thickness_mm_ex = slice_thickness_mm
    slice_thickness_mm_se = slice_thickness_ratio * slice_thickness_mm
 
    # SLR pulses
    rf_ex = rf.slr.dzrf(N, tb, 'ex', ftype, d1, d2)
    rf_se = rf.slr.dzrf(N, tb, 'se', ftype, d1, d2)
 
    # z-grid in mm and normalized spatial variable for abrm
    z_mm = np.linspace(-xlim_mm, xlim_mm, npoints)
    aa_ex, bb_ex = pp.abrm(B1_inho * rf_ex, tb * (z_mm / slice_thickness_mm_ex))
    aa_se, bb_se = pp.abrm(B1_inho * rf_se, tb * (z_mm / slice_thickness_mm_se))
 
    # Magnetization profiles
    M_ex = 2 * np.conj(aa_ex) * bb_ex   # excitation
    M_se = 1j * bb_se * bb_se           # spin echo (crushed)
 
    # Flip angles from the Cayley–Klein parameters: |b| = sin(angle / 2)
    alpha_ex = 2.0 * np.arcsin(np.clip(np.abs(bb_ex), 0.0, 1.0))
    alpha_se = 2.0 * np.arcsin(np.clip(np.abs(bb_se), 0.0, 1.0))
 
    if plot_profiles or savepath is not None:
        fig = plot_slr_profiles(z_mm, M_ex, M_se, alpha_ex, alpha_se,
                                slice_thickness_mm=slice_thickness_mm,
                                slice_thickness_ratio=slice_thickness_ratio,
                                B1_inho=B1_inho, savepath=savepath, show=plot_profiles)
        if not plot_profiles:
            plt.close(fig)
 
    if return_M:
        return alpha_ex, alpha_se, np.abs(M_ex)
    return alpha_ex, alpha_se
 

def echo_modulation_matrix(B1, numEchoes, d1=0.01, d2=0.01, slice_thickness_ratio=1.2, ftype='ls', tb=8., override_Gamma=False, device=None, dtype=tc.float32):
    
    if tc.is_tensor(B1):
        B1 = B1.cpu().numpy()

    folder_path = get_paths()['cache_dir']
    file_name = f'wGamma_slr_numEchoes_{numEchoes}_B1_{B1[0]:.4f}_tb{tb}_slice_thickness_ratio{slice_thickness_ratio}_d1_{d1}_d2_{d2}_ftype_{ftype}.npz'
    file_path = os.path.join(folder_path, file_name)

    if os.path.isfile(file_path) and not override_Gamma:
        # load
        data = np.load(file_path)
        wGamma = data['wGamma']
    
    else:
        # computed once per B1+ value and TBW, then cached in cache_dir (progress is printed by the caller)
        alpha_exc, alpha_ref = slr_flip_angle_profiles(tb=tb, B1_inho=B1, d1=d1, d2=d2, ftype=ftype, slice_thickness_ratio=slice_thickness_ratio)
        GammaFun = refocusing_matrix_function(numEchoes)
        Nz = alpha_exc.size
        wGamma = np.zeros((Nz, numEchoes, numEchoes))
        for nz in np.arange(Nz):
            wGamma[nz] = GammaFun(a=alpha_ref[nz])
        wGamma = np.sin(alpha_exc)[:,None,None] * wGamma
        np.savez(file_path, wGamma=wGamma, alpha_exc=alpha_exc, alpha_ref=alpha_ref)
        
    wGamma_mean = np.mean(wGamma, 0) # sum_m (wGamma_m * r) = sum_m (wGamma_m) * r

    return tc.tensor(wGamma_mean, dtype=dtype, device=device)

def add_noise(y, stdNoise, noiseDist, seed=None):
    
    if seed is not None:
        tc.manual_seed(seed)
    
    if stdNoise == 0.:
        return y

    if noiseDist == 'Rician':
        ch1 = y + tc.normal(0., stdNoise, y.shape, device=y.device)
        ch2 = tc.normal(0., stdNoise, y.shape, device=y.device)
        return tc.sqrt(ch1**2 + ch2**2)
    elif noiseDist == 'Gaussian':
        return y + tc.normal(0., stdNoise, y.shape, device=y.device)
    else:
        raise ValueError('noiseDist not recognized')

def scale_parameter(x, maxVal=1., eps=1e-7, mode='scale'):
    
    if mode == 'unscale':
        y =  x * (maxVal + eps)
    elif mode == 'scale':
        y = x / (maxVal + eps) 
    
    return y

    
def through_plane_weights(factor, dtype=np.float64, tb=2.):
    
    factor = np.round(factor)
    # slice profile of the SLR excitation pulse (Appendix A1)

    xlim = 1.0
    npoints = int(xlim*factor*2e2) + 1

    x_b = np.linspace(-factor*xlim, factor*xlim, npoints)

    d1 = 1e-2
    d2 = 1e-2
    _, _, b = slr_flip_angle_profiles(return_M=True, tb=tb, d1=d1, d2=d2, npoints=npoints, plot_profiles=False)

    dxb = x_b[1] - x_b[0]
    k, x_k = cubic_convolution_kernel(dxb)  #dbx * factor = 0.004, k (1501,), x_k (1501,)
    kb = np.convolve(k, b, mode='same') #kb (2001,)

    # sample dense blurring function 
    x_sampling_step = 1. #1./factor
    x_sampling_stop = factor#1.
    x_sampling_start = 0.5 #x_sampling_step / 2.
    x_sampling_points_pos = np.arange(x_sampling_start, x_sampling_stop, x_sampling_step)
    x_sampling_points = np.concatenate((-np.flip(x_sampling_points_pos),x_sampling_points_pos))
    numIdx = x_sampling_points.size
    x_sampling_points_idx = np.zeros(numIdx, dtype=int)
    for nidx in np.arange(numIdx):
        x_sampling_points_idx[nidx] = np.where(x_b==x_sampling_points[nidx])[0]
    t = kb[x_sampling_points_idx]
    x_t = x_b[x_sampling_points_idx]
        
    t = t / t.sum()
    t, x_t = remove_leading_and_trailing_zeros(t, x_t)

    # if the kernel is even, make it 'artificially' odd by adding a leading 0
    if np.mod(factor,2)==0:
        t = np.concatenate((np.zeros((1, )), t))
        x_t = np.concatenate((x_t[0:1]-x_sampling_step, x_t))
    
    return t.astype(dtype)


def remove_leading_and_trailing_zeros(arr, x):
    arr = np.array(arr)  # Ensure arr is a numpy array
    non_zero_indices = np.nonzero(arr)[0]
    if len(non_zero_indices) == 0:
        return np.array([])  # Return an empty array if all elements are zero
    first_non_zero_index = non_zero_indices[0]
    last_non_zero_index = non_zero_indices[-1]
    return arr[first_non_zero_index:last_non_zero_index + 1], x[first_non_zero_index:last_non_zero_index + 1]

def slice_profile_blur_layer(hrDim, factor, device, tb=2.0, padding_mode='zeros', dtype=tc.float64, adjoint=False):
       
    if dtype == tc.float64:
        dtypen = np.float64
    else:
        dtypen = np.float32
    
    dim = hrDim.size
    
    tpWeights = through_plane_weights(factor, tb=tb, dtype=dtypen)
    tpWeights = tc.tensor(tpWeights, dtype=dtype, device=device)
    padding = (0, 0, tpWeights.shape[0] // 2)
    
    if dim != 3:
        raise ValueError('only 3D data are supported')
    blurKernel = tpWeights.unsqueeze(0).unsqueeze(0)
    if not adjoint:
        blur_layer = tc.nn.Conv3d(in_channels=1, out_channels=1, kernel_size=tuple(blurKernel.shape), bias=False, padding=padding, padding_mode=padding_mode, device=device)
    else:
        blur_layer = tc.nn.ConvTranspose3d(in_channels=1, out_channels=1, kernel_size=tuple(blurKernel.shape), bias=False, padding=padding, padding_mode=padding_mode, device=device)
    blur_layer.weight.data = blurKernel.unsqueeze(0).unsqueeze(0) #ND + 2
    blur_layer.weight.requires_grad = False  # Make weights non-trainable

    return blur_layer

def laplacian_layer(device, padding_mode='zeros', regDim=2, dtype=tc.float32):
    
    if regDim == 2:
        laplWeights2D = tc.tensor(((0., 1., 0.),(1., -4., 1.), (0., 1., 0.)), dtype=dtype, device=device)
        lapl_layer = tc.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=tuple(laplWeights2D.shape), bias=False, padding='same', padding_mode=padding_mode, device=device)
        lapl_layer.weight.data = laplWeights2D.unsqueeze(0).unsqueeze(0)
        lapl_layer.weight.requires_grad = False  # Make weights non-trainable

    else:
        laplWeights_A = tc.tensor(((0., 0., 0.),(0., 1., 0.), (0., 0., 0.)), dtype=dtype, device=device)
        laplWeights_B = tc.tensor(((0., 1., 0.),(1., -6., 1.), (0., 1., 0.)), dtype=dtype, device=device)
        laplWeights3D = tc.stack((laplWeights_A, laplWeights_B, laplWeights_A))
        lapl_layer = tc.nn.Conv3d(in_channels=1, out_channels=1, kernel_size=tuple(laplWeights3D.shape), bias=False, padding='same', padding_mode=padding_mode, device=device)
        lapl_layer.weight.data = laplWeights3D.unsqueeze(0).unsqueeze(0)
        lapl_layer.weight.requires_grad = False  # Make weights non-trainable

    return lapl_layer

    
def apply_warp_3d(Mx, numAngles, numEchoes, hrDim, device, cayley, centered=False, dtype=tc.float64, adjoint=False):
    
    #input: (numAngles, numTE, *hrDim) or raveled
    #output: (numAngles*numTE, *hrDim)
    
    Mx = Mx.view((numAngles, numEchoes, *hrDim))
    
    for na in np.arange(numAngles):
        for ne in np.arange(numEchoes):
            Mx[na,ne] = AffineWarp3D.apply(Mx[na,ne], cayley[0, na], cayley[1, na], hrDim, device, centered, dtype, adjoint)
    Mx = Mx.contiguous().view((numAngles * numEchoes, *hrDim))

    return Mx

def warp_affine_gradient(ii, hrDim, device, cayley, centered=False, dtype=tc.float32):
    # Input Mx: (D, H, W)
    # Output: (numAngles, D, H, W)
    numAngles = cayley.shape[1]
    numba.cuda.select_device(cuda_index(device))

    if centered:
        center = tc.tensor([(d - 1.) / 2. for d in hrDim], dtype=dtype, device=device)  
    else:
        center = None

    ii_tc = ii.view(tuple(hrDim))  # safe input copy
    ii_nb = numba.cuda.as_cuda_array(ii_tc.contiguous())
    rot_grad = []
    trans_grad = []

    for na in range(numAngles):
        rr = cayley[0, na]
        bb = cayley[1, na]
        AA = cayley_to_affine(rr, dtype=dtype)

        if centered:
            bb = center - AA @ center + bb

        AA_nb = numba.cuda.as_cuda_array(AA.contiguous())
        bb_nb = numba.cuda.as_cuda_array(bb.contiguous())
        rot_grad_na, trans_grad_na = compute_imwip_affine_gradients(ii_nb, hrDim, AA_nb, bb_nb, rr, device, dtype, center=center)
        rot_grad.append(rot_grad_na)
        trans_grad.append(trans_grad_na)

    rot_grad = tc.stack(rot_grad).permute(0, 2, 1).reshape((numAngles * 3, *hrDim))
    trans_grad = tc.stack(trans_grad).permute(0, 2, 1).reshape((numAngles * 3, *hrDim))

    return rot_grad, trans_grad


def compute_imwip_affine_gradients(ii, hrDim, AA, bb, cayley, device, dtype, center=None):

    dfdx = tc.zeros(ii.shape, device=device, requires_grad=False, dtype=tc.float32).contiguous()
    dfdy = tc.zeros(ii.shape, device=device, requires_grad=False, dtype=tc.float32).contiguous()
    dfdz = tc.zeros(ii.shape, device=device, requires_grad=False, dtype=tc.float32).contiguous()

    diff_x = numba.cuda.as_cuda_array(dfdx)
    diff_y = numba.cuda.as_cuda_array(dfdy)
    diff_z = numba.cuda.as_cuda_array(dfdz)
    
    diff_x, diff_y, diff_z = imwip.diff_affine_warp(
        ii,
        AA,
        bb,
        backend='numba',
        diff_x=diff_x,
        diff_y=diff_y,
        diff_z=diff_z
    )

    bb_grad = tc.stack([dfdx.ravel(), dfdy.ravel(), dfdz.ravel()]).T.type(dtype)

    co_x, co_y, co_z = tc.meshgrid(
        tc.arange(hrDim[0], dtype=dtype, device=device),
        tc.arange(hrDim[1], dtype=dtype, device=device),
        tc.arange(hrDim[2], dtype=dtype, device=device),
        indexing="ij")
    
    u, v, w = cayley

    P = tc.tensor([
        [ 0,  u, v],
        [-u,  0, w],
        [-v, -w, 0]
    ], dtype=dtype, device=device)

    dP_du = tc.tensor([
        [ 0, 1, 0],
        [-1, 0, 0],
        [ 0, 0, 0]
    ], dtype=dtype, device=device)
    
    dP_dv = tc.tensor([
        [ 0, 0, 1],
        [ 0, 0, 0],
        [-1, 0, 0]
    ], dtype=dtype, device=device)
    
    dP_dw = tc.tensor([
        [0,  0, 0],
        [0,  0, 1],
        [0, -1, 0]
    ], dtype=dtype, device=device)

    I = tc.eye(3, dtype=dtype, device=device)
    IPinv = tc.linalg.inv(I + P)

    # derivatives of (I + P)^-1
    dIPinv_du = -IPinv @ dP_du @ IPinv
    dIPinv_dv = -IPinv @ dP_dv @ IPinv
    dIPinv_dw = -IPinv @ dP_dw @ IPinv

    # derivatives of A = (I - P)(I + P)^-1
    dA_du = (I - P) @ dIPinv_du - dP_du @ IPinv
    dA_dv = (I - P) @ dIPinv_dv - dP_dv @ IPinv
    dA_dw = (I - P) @ dIPinv_dw - dP_dw @ IPinv
    
    co = tc.stack([co_x.ravel(), co_y.ravel(), co_z.ravel()])

    du = dA_du @ co
    dv = dA_dv @ co
    dw = dA_dw @ co
    
    if center is not None:
        center = center.reshape((3, 1))
        du -= dA_du @ center
        dv -= dA_dv @ center
        dw -= dA_dw @ center
    
    dfdx = dfdx.ravel()
    dfdy = dfdy.ravel()
    dfdz = dfdz.ravel()
    diff_u = dfdx*du[0] + dfdy*du[1] + dfdz*du[2]
    diff_v = dfdx*dv[0] + dfdy*dv[1] + dfdz*dv[2]
    diff_w = dfdx*dw[0] + dfdy*dw[1] + dfdz*dw[2]
    rot_grad = tc.stack([diff_u, diff_v, diff_w]).T.type(dtype)
    return rot_grad, bb_grad


def apply_blur_3d(Bx, blur3d_layer, hrDim):
    
    #input and output: (numAngles*numTE, *hrDim)
        
    
    if blur3d_layer.weight.dim() == 5:
        Bx = Bx.unsqueeze(1)   #(numAngles*numTE, *hrDim) to (numAngles*numTE [CHANNELS],1 [BATCHES], *hrDim[IMAGE])
        Bx = blur3d_layer(Bx).squeeze(1) # (numAngles*numTE, 1, *hrDim) to (numAngles*numTE, *hrDim); squeeze(1) keeps the first axis when numAngles*numTE = 1
    elif blur3d_layer.weight.dim() == 3:
        numImages = Bx.shape[0]
        Bx = Bx.view(tuple((numImages*hrDim[0]*hrDim[1],hrDim[2]))).unsqueeze(1)
        Bx = blur3d_layer(Bx).view(tuple((numImages, hrDim[0], hrDim[1], hrDim[2])))
    return Bx

def apply_downsampling_3d(Dx, hrDim, lrDim, factor, device, adjoint=False):
    # Through-plane downsampling by simple decimation (integer factor): keeps the
    # HR slices yy = ceil(factor/2 - 1) + k*factor along the last dimension.
    # input/output size: (numAngles*numTE, *hrDim) <-> (numAngles*numTE, *lrDim)
    # adjoint=1 applies the transpose (zero-filling of the non-sampled slices).

    nImages = Dx.size()[0]
    yy = np.arange(np.ceil(factor/2-1).astype(int), hrDim[2], factor)
    yy = yy[:lrDim[2]].astype(int)
    if not adjoint:
        Dx = Dx[:,:,:,yy]
    else:
        Dxx = tc.zeros((nImages,*hrDim), dtype=Dx.dtype, device=device)
        Dxx[:,:,:,yy] = Dx
        Dx = Dxx

    return Dx

def apply_laplacian_3d(x, lapl_layer, regW=1):
    
    if len(lapl_layer.kernel_size) == 2:
        x = x.unsqueeze(1)
        Lx = regW * lapl_layer(x).squeeze()
    elif len(lapl_layer.kernel_size) == 3:
        x = x.unsqueeze(0).unsqueeze(0)
        Lx = regW * lapl_layer(x).squeeze()
    
    return Lx

def total_variation(x, regW=1, eps=1e-5, regDim=3, TVtype='iso'):
    
    dimx = x.dim()
    if dimx == 4:
        Tx = total_variation_4d(x, regW=regW, eps=eps, regDim=regDim, TVtype=TVtype)
        
    elif dimx == 3:
        Tx = total_variation_3d(x, regW=regW, eps=eps, regDim=regDim, TVtype=TVtype)
    
    else:
        raise ValueError('TV size not supported')
        
    return Tx

def total_variation_3d(x, regW=1, eps=1e-5, regDim=3, TVtype='iso'):
    # https://hal.science/hal-01309685v3/document, Isotropic TV, Neumann boundary condition (reflective)   
    
    diff1 = x[:, 1:, :] - x[:, :-1, :] #tc.cat((x[1:, :] - x[:-1, :], -x[-1:, :])) in case of Dirichlet boundary condition (zeros)
    diffp1 = tc.nn.functional.pad(diff1, (0, 0, 0, 1, 0, 0), "constant", 0) #pad bottom
    diff2 = x[:, :, 1:] - x[:, :, :-1]
    diffp2 = tc.nn.functional.pad(diff2, (0, 1, 0, 0, 0, 0), "constant", 0) #pad right
    
    if regDim == 3:
        diff3 = x[1:, :, :] - x[:-1, :, :]
        diffp3 = tc.nn.functional.pad(diff3, (0, 0, 0, 0, 0, 1), "constant", 0) #pad bottom
        
    if TVtype == 'iso':
        if regDim == 3:
            diff_tv = tc.sqrt(diffp1**2 + diffp2**2 + diffp3**2 + eps**2) - eps
        elif regDim == 2:
            diff_tv = tc.sqrt(diffp1**2 + diffp2**2 + eps**2) - eps

    elif TVtype == 'aniso':
        if regDim == 3:
            diff_tv = tc.abs(diffp1) + tc.abs(diffp2) + tc.abs(diffp3)
        elif regDim == 2:
            diff_tv = tc.abs(diffp1) + tc.abs(diffp2)

    elif TVtype == 'upwind':
        diffp1_w = tc.nn.functional.pad(-diff1, (0, 0, 1, 0, 0, 0), "constant", 0) #pad bottom
        diffp2_w = tc.nn.functional.pad(-diff2, (1, 0, 0, 0, 0, 0), "constant", 0) #pad right
        if regDim == 3:
            diffp3_w = tc.nn.functional.pad(-diff3, (0, 0, 0, 0, 1, 0), "constant", 0) #pad bottom
            diff_tv = tc.sqrt(diffp1**2 + diffp2**2 + diffp3**2 + diffp1_w**2 + diffp2_w**2 + diffp3_w**2 + eps**2) - eps
        elif regDim == 2:
            diff_tv = tc.sqrt(diffp1**2 + diffp2**2 + diffp1_w**2 + diffp2_w**2 + eps**2) - eps
    
    Tx = regW * diff_tv
    
    return Tx

def total_variation_4d(x, regW=1, eps=1e-5, regDim=3, TVtype='iso'):
    # https://hal.science/hal-01309685v3/document, Isotropic TV, Neumann boundary condition (reflective)   
    
    diff1 = x[:, :, 1:, :] - x[:, :, :-1, :] #tc.cat((x[1:, :] - x[:-1, :], -x[-1:, :])) in case of Dirichlet boundary condition (zeros)
    diffp1 = tc.nn.functional.pad(diff1, (0, 0, 0, 1, 0, 0, 0, 0), "constant", 0) #pad bottom
    diff2 = x[:, :, :, 1:] - x[:, :, :, :-1]
    diffp2 = tc.nn.functional.pad(diff2, (0, 1, 0, 0, 0, 0, 0, 0), "constant", 0) #pad right
    
    if regDim == 3:
        diff3 = x[:, 1:, :, :] - x[:, :-1, :, :]
        diffp3 = tc.nn.functional.pad(diff3, (0, 0, 0, 0, 0, 1, 0, 0), "constant", 0) #pad bottom
        
    if TVtype == 'iso':
        if regDim == 3:
            diff_tv = tc.sqrt(diffp1**2 + diffp2**2 + diffp3**2 + eps**2) - eps
        elif regDim == 2:
            diff_tv = tc.sqrt(diffp1**2 + diffp2**2 + eps**2) - eps

    elif TVtype == 'aniso':
        if regDim == 3:
            diff_tv = tc.abs(diffp1) + tc.abs(diffp2) + tc.abs(diffp3)
        elif regDim == 2:
            diff_tv = tc.abs(diffp1) + tc.abs(diffp2)

    elif TVtype == 'upwind':
        diffp1_w = tc.nn.functional.pad(-diff1, (0, 0, 1, 0, 0, 0, 0, 0), "constant", 0) #pad bottom
        diffp2_w = tc.nn.functional.pad(-diff2, (1, 0, 0, 0, 0, 0, 0, 0), "constant", 0) #pad right
        if regDim == 3:
            diffp3_w = tc.nn.functional.pad(-diff3, (0, 0, 0, 0, 1, 0, 0, 0), "constant", 0) #pad bottom
            diff_tv = tc.sqrt(diffp1**2 + diffp2**2 + diffp3**2 + diffp1_w**2 + diffp2_w**2 + diffp3_w**2 + eps**2) - eps
        elif regDim == 2:
            diff_tv = tc.sqrt(diffp1**2 + diffp2**2 + diffp1_w**2 + diffp2_w**2 + eps**2) - eps
    
    Tx = regW * diff_tv
    
    return Tx

def echo_times(deltaTE, numEchoes, device, discard_first_TE=False, dtype=tc.float32, dtypen=np.float32):
    # deltaTE size: (numTE,)
    # TE size:
    if discard_first_TE:
        # shift the TE distribution of one step
        firstVal = 2
        numEchoes += 1
    else:
        firstVal = 1
    
    if device is None:
        multDeltaTE = np.arange(firstVal, numEchoes+1, dtype=dtypen)[:,None].T
    else:
        multDeltaTE = tc.arange(firstVal, numEchoes+1, device=device, dtype=dtype)[:,None].T #(1, numEchoes)
        
    TE = (deltaTE[:,None] * multDeltaTE).ravel() #(numTE,numEchoes) -> (numTE*numEchoes,) e.g. np.cat((10,20,30,..),(20,40,60,..))
    return TE


# ====================================================================================================
# 8. SEPG model, dictionary-based initialisation and MAP reconstruction
# ====================================================================================================

def estimate_tau_r2(PD0_hat, R20_hat, taus_pd, regType, hr_mask=None, eps_TV=1e-10, dtype=tc.float32):
    R_scaling = build_regularizers((1., 1., 1.), regType, PD0_hat.device, eps_TV=eps_TV, dtype=dtype)
    TV_pd = R_scaling[0](PD0_hat)
    TV_t2 = R_scaling[1](R20_hat)
    
    if hr_mask is not None:
        reg_scaling = TV_pd[hr_mask==1].abs().sum() / TV_t2[hr_mask==1].abs().sum()
    else:
        reg_scaling = TV_pd.abs().sum() / TV_t2.abs().sum()

    taus_r2 = reg_scaling * taus_pd
    return taus_r2

def scale_data_and_add_noise(tilde_s, ref_signal, std_noise_after_scaling, noiseDist='Rician', seed=None, noiseless=False):
    """Scale the signal by the reference (WM) signal and add noise with std std_noise_after_scaling."""

    tilde_s = tilde_s / ref_signal

    if not noiseless:
        tilde_s = add_noise(tilde_s, std_noise_after_scaling, noiseDist=noiseDist, seed=seed)

    return tilde_s, std_noise_after_scaling

def simulate_lr_data(factor, numAngles, rotationAnglesDist, numEchoes, deltaTE, tb, device, dtype, ftype='ls', gt_rounding=False, centered=False, slice_thickness_ratio=1.2, force_gt_generation=False):
    """GT maps of the simulations (saved in gt_dir by create_ground_truth_maps, see load_simulation_gt) and the
    noiseless LR images s = A r simulated from them with the SEPG model (Eq. 5)."""
    hr_res = np.array([1., 1., 1.])                                  # isotropic 1 mm HR grid
    lr_res = np.array((hr_res[0], hr_res[1], hr_res[2] * factor))

    PDMap, R2Map, B1Map, masks = create_ground_truth_maps(hr_res, factor, device, dtype=dtype, override=force_gt_generation, rounding=gt_rounding)
    T2Map = gt_t2_from_r2(R2Map)

    hr_dim = np.array(PDMap.shape)
    lr_dim = np.array((hr_dim[0], hr_dim[1], int(hr_dim[2] // factor)))

    # simulate SEPG data
    _, wGamma, B1_values, _, _ = load_sepg_dictionary(device, ftype=ftype, slice_thickness_ratio=slice_thickness_ratio, numEchoes=numEchoes, tb=tb)
    B1_idx_gt = b1_to_index(B1Map, B1_values).ravel()
    b1_unif = 1. * tc.ones((1,), dtype=dtype, device=device)
    B1_idx_unif = b1_to_index(b1_unif, B1_values).ravel()

    r = echo_train_model(PDMap, R2Map, hr_dim=hr_dim, deltaTE=deltaTE, numEchoes=numEchoes, wGamma=wGamma, B1_idx=B1_idx_gt)

    r = r.repeat(numAngles, 1, 1, 1, 1)  # replicate the data to match the number of angles
    opx, opxT, _, _, _, _, _ = build_sr_operator(numEchoes, rotationAnglesDist, numAngles, hr_dim, lr_dim, device, discard_first_TE=False,
                                        centered=centered, dtype=dtype, tb=tb)

    numAngles_SingleImage = 1
    opx_SingleImage, opxT_SingleImage, _, _, _, _, _ = build_sr_operator(numEchoes, rotationAnglesDist, numAngles_SingleImage, hr_dim, lr_dim, device, discard_first_TE=False,
                                        centered=centered, dtype=dtype, tb=tb)

    s = opx(r)

    # compute white matter reference intensity
    pd_wm = 0.65 * tc.ones((1,), dtype=dtype, device=device)
    r2_wm = 1. / (0.075 * 1e3) * tc.ones((1,), dtype=dtype, device=device)
    ref_wm_tissue = echo_train_model(pd_wm, r2_wm, hr_dim=(1,), deltaTE=deltaTE, numEchoes=numEchoes, wGamma=wGamma, B1_idx=B1_idx_unif).ravel()[0]

    return s, ref_wm_tissue, opx, opxT, opx_SingleImage, opxT_SingleImage, wGamma, B1_values, hr_dim, lr_dim, hr_res, lr_res, PDMap, T2Map, R2Map, B1Map, masks

def method_settings(modality):
    """Settings of each method: (SEPG model, first echo discarded, B1+ estimated)."""
    settings = {'t2srr': (False, False, False),          # T2-SRR
                't2srr_no_te1': (False, True, False),    # T2-SRR without the first echo
                't2spring': (True, False, True)}         # T2-SPRING
    if modality not in settings:
        raise ValueError(f"unknown method '{modality}' (use one of {', '.join(settings)})")
    return settings[modality]


def _r2_to_t2(R2):
    """T2 [ms] from R2 [1/ms]: 1/R2 where R2 != 0, 0 elsewhere (background)."""
    nonzero = R2 != 0
    safe_R2 = tc.where(nonzero, R2, tc.ones_like(R2))
    return tc.where(nonzero, 1.0 / safe_R2, tc.zeros_like(R2))

def map_estimation(lr_img, PD_init, R2_init, deltaTE, wGamma, B1_idx, opx, stdNoise, noiseDist, regType, R, reconpath, device, reparametrize=True, r2_soft=0.05, hr_mask=None, T_r2w=np.eye(4, dtype=np.float32), sepg=True, discard_first_TE=False, estimateB1=True, dtype=tc.float32, nitr=1000, lr=1.0, force_recon=False, save_results=True):
    """reparametrize : R2 is optimised through a softplus so that it stays positive. The optimisation
            variable is normalised exactly like the plain one (same scale_parameter / R2_init.max()), so
            both options give variables, gradients and step sizes of the same magnitude in tissue.
       r2_soft : width of the softplus bend, in units of the scaled R2 (R2 / R2_init.max()); it is the only
            place where the two parameterisations differ. Below about r2_soft * R2_init.max() the variable
            is compressed (that is what keeps R2 positive); above it the mapping is the plain scaling.
            With R2_init.max() ~ 0.035 1/ms, the default 0.05 puts the bend at T2 ~ 570 ms: in WM and GM the
            variable and its Jacobian match the plain parameterisation to better than 0.1%.
    """
    if not sepg and estimateB1:
        raise ValueError('It is not possible to estimate B1 without sepg model enabled')

    # the SEPG model below always produces echoes 1..N: with the first echo discarded it would be compared
    # against measured echoes 2..N+1 (misaligned)
    if sepg and discard_first_TE:
        raise ValueError('discard_first_TE=1 is not supported with sepg=1 (model and data echoes would be misaligned)')

    if discard_first_TE:
        lr_img = lr_img[:, 1:]

    suffix = '' if reparametrize else '_no_reparam'       # file names of the MAP maps in reconpath

    reconpath_PD = reconpath + f'/PD_hat{suffix}.nii.gz'
    reconpath_R2 = reconpath + f'/R2_hat{suffix}.nii.gz'
    reconpath_T2 = reconpath + f'/T2_hat{suffix}.nii.gz'
    reconpath_info = reconpath + f'/info{suffix}.pt'

    hr_dim = tuple(PD_init.shape)
    Nr = PD_init.numel()
    numEchoes = lr_img.shape[1]
    numAngles = lr_img.shape[0]

    if sepg:
        # sEPG model
        if not estimateB1 and (wGamma.shape[0] != 1 or B1_idx is not None):
            raise ValueError('wGamma must have size (1, numEchoes, numEchoes) and B1_idx must be None if B1 is not estimated')
        T2_decay = lambda pd, r2: echo_train_model(pd, r2, hr_dim=hr_dim, deltaTE=deltaTE, numEchoes=numEchoes, wGamma=wGamma, B1_idx=B1_idx)
    else:
        # T2 model
        T2_decay = lambda pd, r2: echo_train_model(pd, r2, hr_dim=hr_dim, deltaTE=deltaTE, numEchoes=numEchoes, discard_first_TE=discard_first_TE)

    if os.path.isfile(reconpath_R2) and not force_recon:

        PD = tc.tensor(read_nifti(reconpath_PD, export_all=False), device=device, dtype=dtype)
        R2 = tc.tensor(read_nifti(reconpath_R2, export_all=False), device=device, dtype=dtype)
        T2 = _r2_to_t2(R2)

        saved_data = tc.load(reconpath_info, map_location=device, weights_only=False)   # own file (may hold numpy scalars)
        nit = saved_data['nit']

    else:

        if noiseDist == 'Gaussian':
            loss_fn = tc.nn.MSELoss(reduction='sum')
            f = lambda y, yTilde: 0.5 * loss_fn(y, yTilde)
        elif noiseDist == 'Rician':
            f = lambda y, yTilde: rician_nll(y, yTilde, stdNoise)
        else:
            raise ValueError(f"noiseDist '{noiseDist}' unknown (use 'Gaussian' or 'Rician')")

        if hr_mask is None:
            hr_mask = 1.

        if regType == 'TV':
            # 2 tau TV(.) as in the MAP cost of the article (Eq. 12); R[i] already includes tau
            fr_pd = lambda x: 2. * tc.norm(R[0](x) * hr_mask, p=1)
            fr_r2 = lambda x: 2. * tc.norm(R[1](x) * hr_mask, p=1)
        elif regType == 'Lapl':
            fr_pd = lambda x: 0.5 * tc.norm(R[0](x) * hr_mask, p=2) ** 2
            fr_r2 = lambda x: 0.5 * tc.norm(R[1](x) * hr_mask, p=2) ** 2
        elif regType is not None:
            raise ValueError(f"regType '{regType}' unknown (use 'TV', 'Lapl' or None)")

        # ---- parameterisation: x = [scaled PD, scaled R2] -----------------------------------------------
        # Both blocks are normalised by their own maximum, as before. With reparametrize=True the scaled R2
        # additionally goes through a softplus, which only acts near zero -> same normalisation level.
        pd_scale = lambda pd, mode='scale': scale_parameter(pd, maxVal=PD_init.max(), mode=mode)
        r2_scale = lambda r2, mode='scale': scale_parameter(r2, maxVal=R2_init.detach().max(), mode=mode)

        if reparametrize:
            beta = float(r2_soft)

            def r2_from_x(z):
                # scaled R2: s = beta * softplus(z / beta) -> s > 0, s ~ z and ds/dz ~ 1 for z >> beta
                return r2_scale(beta * tc.nn.functional.softplus(z / beta), mode='unscale')

            def x_from_r2(r2):
                u = (r2_scale(r2, mode='scale') / beta).clamp_min(1e-6)
                return beta * (u + tc.log(-tc.expm1(-u)))      # inverse softplus, stable for small and large u

            x0_r2 = x_from_r2(R2_init.ravel().clamp_min(0.))
        else:
            r2_from_x = lambda x: r2_scale(x, mode='unscale')
            x0_r2 = r2_scale(R2_init.ravel())

        x0 = tc.cat((pd_scale(PD_init.ravel()), x0_r2))

        def costFun(x):
            pd = pd_scale(x[:Nr], mode='unscale')
            r2 = r2_from_x(x[Nr:])
            r = T2_decay(pd, r2).repeat(numAngles, 1, 1, 1, 1)
            cf = f(opx(r), lr_img)
            if regType is not None:
                # regularisation on the physical PD and R2 (not on x): same objective with or without
                # reparametrisation, so the regularisation weights keep their meaning
                cf = cf + fr_pd(pd.reshape(hr_dim)) + fr_r2(r2.reshape(hr_dim))
            return cf

        with tc.no_grad():
            cost0 = float(costFun(x0))

        method = 'l-bfgs'
        options = {'lr': lr,
                   'history_size': 10}
        optimResult = torchmin.minimize(costFun, x0, method, max_iter=nitr, disp=2, options=options)
        xHat = optimResult['x']
        nit = optimResult['nit']
        cost = float(optimResult['fun'])
        # the objective is the same function of (PD, R2) in both parameterisations -> directly comparable
        print(f'cost: initial {cost0:.6e} -> final {cost:.6e} after {int(nit)} iterations '
              f'(reparametrize={bool(reparametrize)})')

        PD = pd_scale(xHat[:Nr], mode='unscale').reshape(hr_dim)
        R2 = r2_from_x(xHat[Nr:2 * Nr]).reshape(hr_dim)

        T2 = _r2_to_t2(R2)

        if save_results:
            save_map_nifti(PD, T_r2w, reconpath_PD, override=force_recon)
            save_map_nifti(R2, T_r2w, reconpath_R2, override=force_recon)
            save_map_nifti(T2, T_r2w, reconpath_T2, override=force_recon)
            tc.save({'nit': nit, 'cost': cost, 'cost0': cost0}, reconpath_info)

    return PD, R2, T2, T2_decay, nit


def _solve_kr_edge(ratio):
    """Solve sin(x)/x = ratio for x in (0, pi) by bisection."""
    lo, hi = 1e-6, np.pi - 1e-6
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.sin(mid) / mid > ratio: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)
 
def b1_phantom_bessel(mask, resolution=(1., 1., 1.), b1_min=0.7, b1_max=1.2):
    """
    Centre-bright B1+ phantom following the zeroth-order spherical Bessel
    (standing-wave) profile of a homogeneous dielectric sphere (Eq. 25):
        B1(r) = b1_max * j0(k*rho),   j0(x) = sin(x)/x
    rho = ellipsoidal radius normalised to the half-extent of `mask`
    (rho = 1 at the mask edge along each axis). k is chosen so that
    B1 = b1_min at the mask edge.

    mask       : bool array (2D or 3D), here the brain mask
    resolution : voxel size per axis (mm); only used for the centroid/extent
    """
    mask = np.asarray(mask, bool)
    res = np.asarray(resolution, float)[:mask.ndim]
    idx = np.nonzero(mask)
    coords = [np.asarray(i, float) * r for i, r in zip(idx, res)]
    c = [x.mean() for x in coords]
    R = [0.5 * (x.max() - x.min()) + 0.5 * r for x, r in zip(coords, res)]

    grids = np.meshgrid(*[np.arange(n) * r for n, r in zip(mask.shape, res)],
                        indexing='ij')
    rho = np.sqrt(sum(((g - ci) / Ri) ** 2 for g, ci, Ri in zip(grids, c, R)))

    x = _solve_kr_edge(b1_min / b1_max) * rho
    b1 = b1_max * np.sinc(x / np.pi)          # np.sinc(t) = sin(pi t)/(pi t)
    # far outside the mask j0 becomes negative: clip at zero
    return np.clip(b1, 0, None).astype(np.float32)
 

def simulation_gt_path(hr_res=1.0):
    """File of the GT maps of the simulations, written by create_ground_truth_maps (run_simulations.py)."""
    return os.path.join(get_paths()['gt_dir'], f'ground_truth_res{float(hr_res)}mm.pt')


def gt_t2_from_r2(R2Map):
    """GT T2 [ms] from R2 [1/ms]: 1 / R2 where R2 > 0, 3000 ms elsewhere (background)."""
    positive_r2 = R2Map > 0
    safe_r2 = tc.where(positive_r2, R2Map, tc.ones_like(R2Map))
    return tc.where(positive_r2, 1. / safe_r2, tc.full_like(R2Map, 3000.0))


def load_simulation_gt(shape=None):
    """GT maps of the simulations, as numpy arrays on the CPU, from the file saved by run_simulations.py:
    {'T2': [ms], 'R2': [1/ms], 'B1': B1+, 'masks': [WM, GM, head, brain, GM + WM, CSF]}.
    shape: HR grid of the reconstructions; the maps are cropped to it, as done in create_ground_truth_maps."""
    path = simulation_gt_path()
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found: run run_simulations.py first')
    saved = tc.load(path, map_location='cpu', weights_only=False)
    crop = (slice(None),) * 3 if shape is None else tuple(slice(0, n) for n in shape)
    R2Map = saved['R2Map'].float()
    return {'T2': gt_t2_from_r2(R2Map).numpy()[crop],
            'R2': R2Map.numpy()[crop],
            'B1': saved['B1Map'].float().numpy()[crop],
            'masks': [np.asarray(m.cpu() if tc.is_tensor(m) else m)[crop] for m in saved['BrainMask']]}


def create_ground_truth_maps(hr_res, factor, device, override=False, rounding=False, dtype=tc.float32):
    # GT PD, R2 and B1+ maps of the simulations (Section 2.2.2.1).
    # B1+: centre-bright spherical Bessel standing wave, 1.2 at the brain centre
    # and 0.7 at the brain edge (Eq. 25).

    savepath = simulation_gt_path(hr_res[0])

    # Check if the output file already exists
    if os.path.exists(savepath) and not override:
        # Load the saved results
        print ('load GT maps')
        saved_data = tc.load(savepath, map_location=device, weights_only=False)   # own file: BrainMask is a numpy array
        PDMap = saved_data['PDMap'].to(dtype)
        R2Map = saved_data['R2Map'].to(dtype)
        B1Map = saved_data['B1Map'].to(dtype)
        BrainMask = saved_data['BrainMask']

    else:
        print ('build GT maps')
        PDMap, R2Map, BrainMask = brainweb_quantitative_maps(hr_res)
        B1Map = b1_phantom_bessel(BrainMask[3], resolution=hr_res, b1_min=0.7, b1_max=1.2) # BrainMask[3]: brain

        PDMap = tc.tensor(PDMap, dtype=dtype, device=device)
        R2Map = tc.tensor(R2Map, dtype=dtype, device=device)
        B1Map = tc.tensor(B1Map, dtype=dtype, device=device)

        # Save the results
        output_data = {
            'PDMap': PDMap,
            'R2Map': R2Map,
            'B1Map': B1Map,
            'BrainMask': BrainMask
        }
        tc.save(output_data, savepath)
    
    numSlices = int((PDMap.shape[-1] // factor) * factor)
    PDMap = PDMap[:, :, :numSlices]
    R2Map = R2Map[:, :, :numSlices]
    B1Map = B1Map[:, :, :numSlices]
    
    if rounding:
        PDMap = PDMap.round(decimals=2)
        R2Map = R2Map.round(decimals=4)
        B1Map = B1Map.round(decimals=3)

    BrainMask = [b[:, :, :numSlices] for b in BrainMask]
    
     
    return PDMap, R2Map, B1Map, BrainMask

def dictionary_path(numEchoes=16, tb=2., slice_thickness_ratio=1.2, ftype='ls'):
    """File of the SEPG dictionary in cache_dir, written by create_dictionary.py and read by load_sepg_dictionary
    (with the suffix _demo in demo mode, as the demo dictionary has a coarser grid)."""
    name = f'sepg_slr_dict_numEchoes_{numEchoes}_tb{float(tb)}'
    if slice_thickness_ratio != 1.0:
        name += f'_sliceThickness{slice_thickness_ratio}'
    if ftype != 'ls':
        name += f'_ftype_{ftype}'
    return os.path.join(get_paths()['cache_dir'], name + ('_demo' if DEMO else '') + '.pt')


def load_sepg_dictionary(device, ftype='ls', tb=4., slice_thickness_ratio=1.2, sepg=True, discard_first_TE=False, estimateB1=True, numEchoes=16):
    # wGamma is scaled by the value wGamma[0,0] calculated at the reference B1 value (1.0)

    # main outputs:
    # par_dict: dictionary of SEPG decays (computed using slr or without) of size (1, numB1, numR2, numEchoes) if B1 is estimated, (1, 1, numR2, numEchoes) if B1 is not estimated
    # OR dictionary of SE decays of size (1, 1, numR2, numEchoes)
    # R2_values: R2 values discrete lsit (numR2,)
    # wGamma: multiplicative sEPG matrix of size (numB1, numEchoes, numEchoes) if B1 is estimated, (1, numEchoes, numEchoes) if B1 is not estimated, [None] if SE model
    # B1_values: B1 values discrete list (numB1,) if B1 is estimated, (1, ) if B1 is not estimated, [None] if SE model
    # b1_idx: index of the reference B1 value (1.0) in the B1_values array, [None] if SE model

    dict_file_path = dictionary_path(numEchoes, tb, slice_thickness_ratio, ftype)
    if not os.path.exists(dict_file_path):
        raise FileNotFoundError(f'{dict_file_path} not found: run create_dictionary.py (tb = {tb:g})')

    sepg_dictionary = tc.load(dict_file_path, map_location=device, weights_only=True)
    R2_values = sepg_dictionary['R2_values']

    if sepg:

        par_dict = sepg_dictionary['sepg_dict'].unsqueeze(0)

        B1_values = sepg_dictionary['B1_values']
        b1ref_idx = tc.where(B1_values.round(decimals=4)==1.)[0]
        wGamma = sepg_dictionary['wGamma']
        

        wGamma = wGamma / wGamma[b1ref_idx, 0, 0]

        if not estimateB1:
            par_dict = par_dict[:,:,b1ref_idx:b1ref_idx+1, :]
            B1_values = B1_values[b1ref_idx:b1ref_idx+1, :]
            wGamma = wGamma[b1ref_idx:b1ref_idx+1, :, :]
            b1ref_idx = tc.zeros(1, dtype=tc.int64, device=device)
    else:
        par_dict = sepg_dictionary['se_dict'].unsqueeze(0)

        B1_values = None
        b1ref_idx = None
        wGamma = None

    if discard_first_TE:
        par_dict = par_dict[:, :, :, 1:]

    # normalization
    par_dict = par_dict / tc.linalg.norm(par_dict, ord=2, dim=3, keepdim=True)

    return par_dict, wGamma, B1_values, R2_values, b1ref_idx

def b1_to_index(B1Map, B1_values):

    if B1Map.max() > 2:
        raise ValueError('B1Map values should be in the range [0, 2]')

    B1min = B1_values.min()
    B1step = B1_values[1] - B1_values[0]        
    B1_idx = tc.round((B1Map - B1min) / B1step).to(tc.int64)
    
    return B1_idx


def echo_train_model(PD, R2, hr_dim=None, deltaTE=None, numEchoes=None, wGamma=None, B1_idx=None, discard_first_TE=False, reshape=True):

    '''
    if wGamma is None, the function will return the SE model.
    if wGamma is provided, and wGamma.shape[0]==1, the function will return the sEPG model without B1 estimation.
    if wGamma is provided, and wGamma.shape[0]>1, the function will return the sEPG model with B1 estimation.
    '''

    PD = PD.ravel()
    R2 = R2.ravel()
    
    TE = echo_times(deltaTE, numEchoes, PD.device, discard_first_TE=discard_first_TE)  # (numEchoes,)
    
    numAngles = TE.numel() // TE.unique().numel()
    # SE model
    r = PD[:, None].T * tc.exp(-TE[:, None] * R2[:, None].T) # (numAngles * numEchoes, Nr)
    
    # Extend using sEPG model
    if wGamma is not None:
        Nr = PD.numel()
        wGamma = wGamma[:,:numEchoes,:numEchoes]
        r = r.view((numAngles, numEchoes, Nr))

        if wGamma.shape[0]==1:
            wGamma = wGamma[0] #reduce wGamma
            r = tc.einsum('rc,lcn->nlr', wGamma, r) #(Nr, numAngles, numEchoes)
        else:
            if B1_idx is not None:
                r = tc.einsum('nrc,lcn->nlr', wGamma[B1_idx], r)

            else:
                r = tc.einsum('nrc,lcn->nlr', wGamma, r)

        if reshape:
            r = r.permute((1,2,0)) #(numAngles, numEchoes, Nr)
            
    if reshape:
        r = r.view((numAngles, numEchoes, *hr_dim))
        
    return r


def dictionary_matching(sr_img0, ftype='ls', sepg=True, slice_thickness_ratio=1.2,
                              discard_first_TE=False, estimateB1=True, batch_size=250,
                              tb=4., plot_idx=None, plot_kwargs=None):
    """Voxel-wise dictionary matching (global minimum per voxel). Returns

        R2_hat, B1_hat, B1_idx_hat, b1ref_idx, B1_values, wGamma

    (B1 outputs are None if B1 is not estimated).

    plot_idx    : index of one voxel in sr_img0 (mask[mask] order) whose cost space is plotted
                  with plot_search_space; None = no plot
    plot_kwargs : extra keyword arguments for plot_search_space (T2_lim, true, b1_ref, cmax, fname)
    """
    device = sr_img0.device
    numEchoes = sr_img0.shape[1]          # as before: number of echoes BEFORE discarding the first one
    par_dict, wGamma, B1_values, R2_values, b1ref_idx = load_sepg_dictionary(
        device, ftype=ftype, slice_thickness_ratio=slice_thickness_ratio,
        numEchoes=numEchoes, tb=tb, sepg=sepg, discard_first_TE=discard_first_TE,
        estimateB1=estimateB1)

    if discard_first_TE:
        sr_img0 = sr_img0[:, 1:]
    Ne = sr_img0.shape[1]

    # unit 2-norm data and dictionary (no-op for the dictionary if it is already normalized)
    par_dict = par_dict[..., :Ne].double()
    par_dict = par_dict / tc.linalg.vector_norm(par_dict, dim=-1, keepdim=True)
    sr = sr_img0 / tc.linalg.vector_norm(sr_img0, dim=1, keepdim=True)
    sr = sr[:, None, None, :]                                # (Ns, 1, 1, Ne)

    if plot_idx is not None and not (0 <= plot_idx < sr.shape[0]):
        raise ValueError(f'plot_idx {plot_idx} out of range (0..{sr.shape[0] - 1})')

    keys = ['R2_hat', 'B1_hat', 'B1_idx_hat']
    res = {k: [] for k in keys}
    for i in tqdm(range(int(np.ceil(sr.shape[0] / batch_size)))):
        sl = slice(i * batch_size, min((i + 1) * batch_size, sr.shape[0]))
        pv = plot_idx - sl.start if (plot_idx is not None and sl.start <= plot_idx < sl.stop) else None
        out = match_dictionary_batch(sr[sl], par_dict, B1_values, R2_values, sepg=sepg,
                               plot_vx=pv, plot_kwargs=plot_kwargs)
        for k, v in zip(keys, out):
            res[k].append(v)
    for k in keys:
        res[k] = None if res[k][0] is None else tc.cat(res[k])
    if not (sepg and estimateB1):
        for k in keys[1:]:
            res[k] = None

    return res['R2_hat'], res['B1_hat'], res['B1_idx_hat'], b1ref_idx, B1_values, wGamma


def pd_least_squares(R2_hat, sr_img0, deltaTE, numEchoes, wGamma, B1_idx_hat, dtype=tc.float32, sepg=True, discard_first_TE=False, estimateB1=True):
    
    # inputs:

    device = R2_hat.device
    Ns_masked = sr_img0.shape[0]

    # compute model without PD (assume PD = 1 for all voxels)
    PD_ones = tc.ones((Ns_masked, 1), dtype=dtype, device=device) 
    if sepg:
        if not estimateB1 and (wGamma.shape[0] != 1 or B1_idx_hat is not None):
            raise ValueError('wGamma must have size (1, numEchoes, numEchoes) and B1_idx_hat must be None if B1 is not estimated')
        x = echo_train_model(PD_ones, R2_hat, deltaTE=deltaTE[0:1], numEchoes=numEchoes, wGamma=wGamma, B1_idx=B1_idx_hat, reshape=False) #(Ns_masked, 1, numEchoes)
    else:
        x = echo_train_model(PD_ones, R2_hat, deltaTE=deltaTE[0:1], numEchoes=numEchoes, discard_first_TE=discard_first_TE, reshape=False).T.unsqueeze(1) #(Ns_masked, numEchoes, 1)

    # apply linear regression
    x_Tx = tc.bmm(x, x.transpose(1, 2)) # (Ns_masked, 1, numEchoes) @ (Ns_masked, numEchoes, 1) = (Ns_masked, 1, 1) 
    y = sr_img0.squeeze().unsqueeze(2) # (Ns_masked, numEchoes, 1)
    x_Ty =  tc.bmm(x, y) # (Ns_masked, 1, numEchoes) x (Ns_masked, numEchoes, 1)
    PD_hat = (x_Ty / x_Tx).squeeze() # (Ns_masked, 1)
    return PD_hat

def recompose_initialization_maps(hr_dim, PD_hat, R2_hat, B1_hat, B1_idx_hat, b1ref_idx, nonzeromask, sepg=True, estimateB1=True, dtype=tc.float32):
    
    device = PD_hat.device
    Nr = np.prod(hr_dim)
    
    if sepg and estimateB1:
            B1_init = tc.ones(Nr, dtype=dtype, device=device)
            B1_init[nonzeromask] = B1_hat
            B1_init = B1_init.reshape(tuple(hr_dim))
            B1_idx = b1ref_idx * tc.ones(Nr, dtype=tc.int64, device=device)
            B1_idx[nonzeromask] = B1_idx_hat
    else:
        B1_init = None
        B1_idx = None
        
    PD_init = tc.zeros(Nr, dtype=dtype, device=device)
    PD_init[nonzeromask] = PD_hat
    PD_init = PD_init.reshape(tuple(hr_dim))

    R2_init = tc.zeros(Nr, dtype=dtype, device=device)
    R2_init[nonzeromask] = R2_hat
    R2_init = R2_init.reshape(tuple(hr_dim))

    return PD_init, R2_init, B1_init, B1_idx


# ---- dictionary matching -------------------------------------------------------------------------------------


def _to_np(x):
    """Torch tensor (any device) or array -> flat float64 numpy array."""
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).ravel()


def _match_cost(d, s):
    """||d - s|| for atoms d [NdR2, NdB1, Ne] and data s [batch, Ne].
    Both are renormalised in float64: float32 unit vectors have |x|^2 = 1 +- ~1e-7, which is as large
    as the distance^2 between neighbouring B1 atoms, so 2 - 2<d,s> needs exact unit norms."""
    out_dtype = s.dtype
    d = d.double()
    d = d / tc.linalg.vector_norm(d, dim=-1, keepdim=True)
    s = s.double()
    s = s / tc.linalg.vector_norm(s, dim=-1, keepdim=True)
    inner = tc.einsum('rbe,ne->nrb', d, s)
    return tc.sqrt(tc.clamp(2. - 2. * inner, min=0.)).to(out_dtype)


def match_dictionary_batch(lr_img0b, par_dict, B1_values, R2_values, sepg=True,
                     plot_vx=None, plot_kwargs=None):
    """Voxel-wise dictionary matching.
 
    lr_img0b : [batch, 1, 1, numEchoes]   echo trains with unit 2-norm
    par_dict : [1, NdR2, NdB1, numEchoes] dictionary with unit 2-norm (same echoes as the data)
 
    Returns R2_hat, B1_hat, B1_idx of the global best match (B1 outputs None without B1 estimation).
    """
    numEchoes = lr_img0b.shape[-1]
    d = par_dict[0, ..., :numEchoes]                         # [NdR2, NdB1, Ne]
    s = lr_img0b[:, 0, 0, :]                                 # [batch, Ne]
    NdB1 = d.shape[1]
 
    # unit-norm vectors: ||d - s||^2 = 2 - 2 <d, s>  (no [batch, NdR2, NdB1, Ne] tensor needed)
    cost = _match_cost(d, s)                                 # [batch, NdR2, NdB1], float64 inner product
    
    # best R2 for every B1, then best B1
    cost_b1, r2_idx_b1 = cost.min(dim=1)                     # [batch, NdB1]
    min_vals, B1_idx = cost_b1.min(dim=1)                    # [batch]
    R2_idx = r2_idx_b1.gather(1, B1_idx[:, None])[:, 0]
    R2_hat = R2_values[R2_idx, 0]
 
    if not sepg or NdB1 == 1:
        return R2_hat, None, None
 
    B1_hat = B1_values[B1_idx, 0]
 
    if plot_vx is not None:
        plot_search_space(cost[plot_vx], B1_values, R2_values, **(plot_kwargs or {}))
 
    return R2_hat, B1_hat, B1_idx


def _log_axis_common_exponent(axis, lo, hi, exp):
    """Log-scaled axis with plain tick labels: ticks at 1,2,3,4,5,6,8 x 10^k inside [lo, hi] (thinned to
    1,2,5 if too many), labelled as value / 10^exp, so the exponent can be written once in the label."""
    ks = range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
    for subs in ((1, 2, 3, 4, 5, 6, 8), (1, 2, 5), (1,)):
        ticks = [m * 10. ** k for k in ks for m in subs if lo <= m * 10. ** k <= hi]
        if len(ticks) <= 7:
            break
    axis.set_major_locator(mpl.ticker.FixedLocator(ticks))
    axis.set_minor_locator(mpl.ticker.NullLocator())
    axis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v / 10. ** exp:g}'))
    axis.set_minor_formatter(mpl.ticker.NullFormatter())


def plot_search_space(cost, B1_values, R2_values, T2_lim=None, true=None, cmax=None, min_sep=0.05,
                      max_minima=3, fname=None, show=True, save_mode='off', R2_lim=None,
                      save_dir=None):
    """Plot the dictionary-matching cost of one voxel over the (B1, R2) grid.

    Panel A shows the cost map with R2 [1/ms] on the y-axis; returned minima report T2 [ms].

    cost      : [NdR2, NdB1] matching cost of one voxel
    R2_lim    : (min, max) R2 range [1/ms] kept in the plot (y-axis of panel A); None = whole dictionary
                range (recommended, so the minimum is never cropped). The rows outside are removed before
                the B1 profile and the minima are computed.
    T2_lim    : same as R2_lim, given as a T2 range [ms] (older option; if both are given, both apply)
    true      : optional (B1, T2) of the simulated ground truth, marked with a cross
    cmax      : optional upper colour limit, as a multiple of the minimum cost (default: max cost)
    min_sep   : minimum B1 distance between two reported minima (ignores ripple dips)
    max_minima: number of local minima of the B1 profile that are marked (lowest first)

    fname     : file name without extension. save_mode='off': saved as given (path included), if not None
    save_mode : 'on' -> the figure is saved as PDF and PNG in save_dir (created if missing), with the base
                name of fname (default 'search_space'); 'off' -> as before
    save_dir  : folder used when save_mode='on' (default: figures_dir of paths.json)

    Returns fig, minima: list of (B1, T2, cost) of the marked local minima, best first.
    """
    c = cost.detach().cpu().numpy() if hasattr(cost, 'detach') else np.asarray(cost, float)
    b1 = _to_np(B1_values)
    r2 = _to_np(R2_values)

    # R2 [1/ms] -> T2 [ms], keep the requested range, sort by increasing T2
    with np.errstate(divide='ignore'):
        t2 = 1. / r2
    keep = np.isfinite(t2)
    if T2_lim is not None:
        keep &= (t2 >= T2_lim[0]) & (t2 <= T2_lim[1])
    if R2_lim is not None:
        keep &= (r2 >= R2_lim[0]) & (r2 <= R2_lim[1])
    if not keep.any():
        raise ValueError('R2_lim / T2_lim leave no dictionary entries')
    order = np.argsort(t2[keep])
    t2 = t2[keep][order]
    c = c[keep][order]
    r2s = 1. / t2                                               # R2 [1/ms] for panel A (descending)
    vmin = max(c.min(), 1e-6)
    vmax = min(c.max(), vmin * cmax) if cmax is not None else c.max()

    # profile along B1 (best T2 at each B1) and its local minima
    prof = c.min(axis=0)
    it2 = c.argmin(axis=0)
    left = np.r_[np.inf, prof[:-1]]
    right = np.r_[prof[1:], np.inf]
    cand = np.flatnonzero((prof <= left) & (prof <= right))
    cand = cand[np.argsort(prof[cand])]                       # lowest first
    picked = []
    for k in cand:
        if all(abs(b1[k] - b1[j]) >= min_sep for j in picked):
            picked.append(k)
        if len(picked) == max_minima:
            break
    minima = [(b1[k], t2[it2[k]], prof[k]) for k in picked]

    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
                         'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8,
                         'ytick.labelsize': 8, 'legend.fontsize': 8,
                         'pdf.fonttype': 42, 'savefig.dpi': 600})
    fig, (axA, axB, axL) = plt.subplots(1, 3, figsize=(240 / 25.4, 3.2), layout='constrained',
                                        gridspec_kw={'width_ratios': [1.2, 1., 0.75]})
    axL.axis('off')                                            # column reserved for the legend
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e']
    shapes = ['o', 's', 'D']
    mk_gt = dict(marker='x', ms=7, color='#00bfff', mew=1.6, ls='none')

    # ---- A: cost map over (B1, R2) ------------------------------------------
    pm = axA.pcolormesh(b1, r2s, c, cmap='magma_r', shading='nearest',
                        norm=LogNorm(vmin=vmin, vmax=vmax), rasterized=True)
    levels = np.geomspace(vmin, vmax, 7)[1:-1]
    axA.contour(b1, r2s, c, levels=levels, colors='white', linewidths=0.5, alpha=0.7)
    axA.plot(b1, r2s[it2], color='white', lw=0.8, ls=':', alpha=0.9)         # best R2 at each B1
    for n, (bm, tm, _) in enumerate(minima):
        axA.plot(bm, 1. / tm, marker=shapes[n], ms=6, mfc='none', mec=colors[n], mew=1.6,
                 ls='none')
    if true is not None:
        axA.plot(true[0], 1. / true[1], **mk_gt)
    axA.set_xlabel(r'$B_1$')
    axA.set_ylabel(r'$R_2$ [ms$^{-1}$]')
    axA.set_ylim(r2s.min(), r2s.max())
    cexp = int(np.floor(np.log10(vmin)))                      # common exponent of the cost axes
    clab = rf'cost value [$10^{{{cexp}}}$]'
    cb = fig.colorbar(pm, ax=axA, pad=0.02)
    _log_axis_common_exponent(cb.ax.yaxis, vmin, vmax, cexp)
    cb.set_label(clab)

    # ---- B: profile along B1 (minimum over T2) and its local minima ----------
    axB.plot(b1, prof, color='k', lw=1.4)
    for n, (bm, tm, cm) in enumerate(minima):
        if n == 0:
            tag = 'global minimum'
        else:
            tag = 'local minimum'
        lab = rf'{tag}:' + '\n' + rf'$B_1$={bm:.2f}, $R_2$={1. / tm:.4f} ms$^{{-1}}$'
        axB.plot(bm, cm, marker=shapes[n], ms=6, mfc='none', mec=colors[n], mew=1.6, ls='none',
                 label=lab)
    if true is not None:
        axB.plot([], [], **mk_gt, label='GT:\n' + rf'$B_1$={true[0]:.2f}, $T_2$={true[1]:.1f} ms, '
                                        rf'$R_2$={1. / true[1]:.4f} ms$^{{-1}}$')
    axB.set_yscale('log')
    _log_axis_common_exponent(axB.yaxis, *axB.get_ylim(), cexp)
    axB.set_xlabel(r'$B_1$')
    axB.set_ylabel(clab)
    axB.set_xlim(b1.min(), b1.max())
    axB.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    axB.spines[['top', 'right']].set_visible(False)
    axB.grid(True, lw=0.4, color='0.88')

    # legend (minima + GT) in its own column; differences written below it, left-aligned
    # with the marker symbols (borderpad=0 and a short handle put the markers at x=0)
    h, l = axB.get_legend_handles_labels()
    axL.legend(h, l, frameon=False, loc='lower left', bbox_to_anchor=(0, 0.42),
               borderaxespad=0, borderpad=0, handlelength=1.0, handletextpad=0.6,
               labelspacing=0.8, fontsize=7)
    t0 = minima[0][1] if minima else None
    diffs = [rf'$\Delta R_2$={1. / tm - 1. / t0:+.4f} ms$^{{-1}}$'      # local - global
             for (_, tm, _) in minima[1:]]
    if diffs:
        axL.text(0, 0.36, r'$R_2$ difference between minima:' + '\n' + '\n'.join(diffs), transform=axL.transAxes, ha='left', va='top',
                 multialignment='center', fontsize=7, linespacing=1.4)
    fig.get_layout_engine().set(wspace=0.08)

    for ax, lab in zip((axA, axB), 'AB'):
        ax.text(-0.02, 1.03, lab, transform=ax.transAxes, fontsize=12,
                fontweight='bold', ha='right', va='bottom')

    if str(save_mode).lower() in ('on', 'true', '1'):
        save_dir = save_dir or get_paths()['figures_dir']
        os.makedirs(save_dir, exist_ok=True)
        base = os.path.join(save_dir, os.path.basename(fname) if fname else 'search_space')
        for ext in ('pdf', 'png'):
            fig.savefig(f'{base}.{ext}', bbox_inches='tight')
        print(f'plot_search_space: saved {base}.pdf / .png')
    elif fname is not None:
        for ext in ('pdf', 'png'):
            fig.savefig(f'{fname}.{ext}', bbox_inches='tight')
    if show:
        plt.show()
    return fig, minima 

# ---- SEPG model ----------------------------------------------------------------------------------------------


class _Progress:
    """Elapsed time and ETA for a loop of `total` steps, printed at most every `every_s` seconds (and at
    the end). GPU work is asynchronous, so the device is synchronised before each print for honest times."""

    def __init__(self, total, label, every_s=15., verbose=True, device=None):
        import time
        self.device = tc.device(device) if device is not None else None
        self._time = time.time
        self.total, self.label, self.every_s, self.verbose = max(int(total), 1), label, every_s, verbose
        self.done, self.t0 = 0, self._time()
        self.last = self.t0

    @staticmethod
    def _fmt(sec):
        sec = int(round(sec))
        h, rem = divmod(sec, 3600)
        m, s_ = divmod(rem, 60)
        return f'{h}h{m:02d}m{s_:02d}s' if h else f'{m:02d}m{s_:02d}s'

    def update(self, n=1):
        self.done += n
        now = self._time()
        if not self.verbose or (now - self.last < self.every_s and self.done < self.total):
            return
        if self.device is not None and self.device.type == 'cuda':
            tc.cuda.synchronize(self.device)          # this GPU only (no context on cuda:0)
            now = self._time()
        self.last = now
        el = now - self.t0
        eta = el / self.done * (self.total - self.done)
        end = '  done' if self.done >= self.total else f'  ETA {self._fmt(eta)}'
        print(f'[{self.label}] {self.done}/{self.total} ({100 * self.done / self.total:.0f}%), '
              f'elapsed {self._fmt(el)}{end}', flush=True)


def _empty_cache(device):
    """Release cached blocks on `device` only (no-op on CPU). A bare tc.cuda.empty_cache() acts on the
    current device (cuda:0 by default) and would create a CUDA context there."""
    device = tc.device(device)
    if device.type == 'cuda':
        with tc.cuda.device(device):
            tc.cuda.empty_cache()


def _legendre_basis_3d(x, degree):
    """Tensor-product Legendre polynomials of total degree <= degree.

    x : (n, 3) coordinates in [-1, 1]
    Returns B (n, nTerms) and the list of (i, j, k) degrees, sorted by total degree, so the first
    columns are the basis of every lower degree (used for the coarse-to-fine fit). Column 0 = 1."""
    P = []
    for a in range(3):
        t = x[:, a]
        L = [tc.ones_like(t), t]
        for k in range(1, degree):
            L.append(((2 * k + 1) * t * L[k] - k * L[k - 1]) / (k + 1))
        P.append(L[:degree + 1])
    terms = sorted([(i, j, k) for i in range(degree + 1) for j in range(degree + 1) for k in range(degree + 1)
                    if i + j + k <= degree], key=lambda t: (sum(t), t))
    B = tc.stack([P[0][i] * P[1][j] * P[2][k] for i, j, k in terms], 1)
    return B, terms


def _concave_quadratic_fit(G, g, c0, terms, eps=1e-6, maxiter=500):
    """Least squares for a degree-2 Legendre polynomial with a concave quadratic part (centre-bright field:
    negative semidefinite Hessian, so B1 has no interior minimum and cannot rise toward the edges along any
    line). Solves min_c 0.5 c'Gc - g'c with the quadratic form Q(c) <= 0, parametrised as Q = -L L'
    (L lower triangular) and optimised with L-BFGS from the unconstrained solution with Q projected on the
    negative semidefinite cone. G = A'A, g = A'y (numpy, float64, divided by the number of rows);
    c0 = unconstrained coefficients; terms = list of (i, j, k) degrees of the Legendre basis.
    Returns (c, active): coefficients (numpy) and whether the constraint changed the solution."""
    import numpy as np
    from scipy.optimize import minimize
    i0 = terms.index((0, 0, 0))
    lin = [terms.index(t) for t in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    dia = [terms.index(t) for t in ((2, 0, 0), (0, 2, 0), (0, 0, 2))]
    crs = {(0, 1): terms.index((1, 1, 0)), (0, 2): terms.index((1, 0, 1)), (1, 2): terms.index((0, 1, 1))}
    # Legendre P2(t) = 1.5 t^2 - 0.5 -> Q_ii = 1.5 c_ii ; cross term t_i t_j -> Q_ij = 0.5 c_ij
    c0 = np.asarray(c0, float)
    Q0 = np.zeros((3, 3))
    for a in range(3):
        Q0[a, a] = 1.5 * c0[dia[a]]
    for (a, b), k in crs.items():
        Q0[a, b] = Q0[b, a] = 0.5 * c0[k]
    w, V = np.linalg.eigh(Q0)
    if w.max() <= 0:
        return c0, False                                 # already centre-bright: nothing to do
    tri = np.tril_indices(3)
    L0 = np.linalg.cholesky(-(V * np.minimum(w, -eps)) @ V.T)

    def coeffs(p):
        c = np.zeros(len(terms))
        c[i0], c[lin] = p[0], p[1:4]
        L = np.zeros((3, 3)); L[tri] = p[4:]
        Q = -L @ L.T
        for a in range(3):
            c[dia[a]] = Q[a, a] / 1.5
        for (a, b), k in crs.items():
            c[k] = 2. * Q[a, b]
        # the -0.5 constant of each P2 is part of the Legendre column itself, so c[i0] stays free
        return c, L

    def fun(p):
        c, L = coeffs(p)
        r = G @ c - g
        S = np.zeros((3, 3))
        for a in range(3):
            S[a, a] = r[dia[a]] / 1.5
        for (a, b), k in crs.items():
            S[a, b] = S[b, a] = r[k]
        dL = -2. * S @ L
        grad = np.concatenate([[r[i0]], r[lin], dL[tri]])
        return 0.5 * c @ G @ c - g @ c, grad

    p0 = np.concatenate([[c0[i0]], c0[lin], L0[tri]])
    res = minimize(fun, p0, jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter, gtol=1e-12, ftol=1e-15))
    c, _ = coeffs(res.x)
    return c, True


# filled by _smooth_field_select when dictionary_estimation(show_distribution=True) sets it to a dict (None = off)
_FIELD_FIT_DIAG = None


def _eval_field_poly(diag, zyx):
    """Evaluate the fitted smooth field (coefficients stored in diag) at voxel coordinates zyx (n, 3)."""
    lo, hi = np.asarray(diag['lo'], float), np.asarray(diag['hi'], float)
    x = 2. * (np.asarray(zyx, float) - lo) / np.maximum(hi - lo, 1.) - 1.
    B, _ = _legendre_basis_3d(tc.as_tensor(x, dtype=tc.float64), int(diag['degree']))
    return (B @ tc.as_tensor(np.asarray(diag['coef']), dtype=tc.float64)).numpy()


def plot_smooth_field_distribution(diag, axes=(0, 1, 2), tube=1, savepath=None, show=True, title=None):
    """Smooth-field B1 fit (Eq. 15, Algorithm 1) on 1D cuts through the fit mask.

    For each axis in `axes`: the fit voxels in a thin tube (+/- tube voxels) along that axis through the
    median position of the fit voxels, with the voxel-wise global minimum (grey), the candidate minimum
    assigned to each voxel (fitted), the other candidate where it differs, and the fitted field along the
    line. Last panel: distribution of the residuals (assigned minimum - field) of all fit voxels.
    diag : dict filled by _smooth_field_select (dictionary_estimation(show_distribution=True))."""
    shape = tuple(diag['shape'])
    zyx = np.stack(np.unravel_index(np.asarray(diag['vox']), shape), 1)
    y, f = np.asarray(diag['b_assigned']), np.asarray(diag['fit'])
    y_glob, y_other, bfree = np.asarray(diag['b_global']), np.asarray(diag['b_other']), np.asarray(diag['b_free'])
    c = np.round(np.median(zyx, 0)).astype(int)
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    axs = ax.ravel()
    handles, labels = [], []
    for k, a in enumerate(list(axes)[:3]):
        o = [q for q in range(3) if q != a]
        s_ = (np.abs(zyx[:, o[0]] - c[o[0]]) <= tube) & (np.abs(zyx[:, o[1]] - c[o[1]]) <= tube)
        axk = axs[k]
        if not s_.any():
            axk.set_title(f'axis {a}: no fit voxels on the line')
            continue
        pos = zyx[s_, a]
        t = np.arange(pos.min(), pos.max() + 1)
        line = np.tile(c.astype(float), (t.size, 1))
        line[:, a] = t
        axk.scatter(pos, bfree[s_], s=4, c='0.7', label='voxel-wise global minimum', zorder=1)
        df_ = y_other[s_] != y[s_]
        if df_.any():
            axk.scatter(pos[df_], y_other[s_][df_], s=10, marker='x', c='#BA7517', lw=0.8, zorder=2,
                        label='other minimum (not assigned)')
        axk.scatter(pos, y[s_], s=10, c='#1D9E75', zorder=3, label='assigned minimum (fitted)')
        axk.plot(t, _eval_field_poly(diag, line), color='#534AB7', lw=2, label='fitted field', zorder=4)
        axk.set_xlabel(f'voxel index along axis {a}  (axis {o[0]} = {c[o[0]]}, axis {o[1]} = {c[o[1]]}, '
                       rf'tube $\pm${tube})')
        axk.set_ylabel('B1')
        moved = int((y_glob[s_] != y[s_]).sum())
        axk.set_title(f'cut along axis {a}: {int(s_.sum())} fit voxels, {moved} on their second minimum')
        if not handles:
            handles, labels = axk.get_legend_handles_labels()
    res = y - f
    axh = axs[3]
    lim = np.percentile(np.abs(res), 99.5) * 1.2 + 1e-6
    axh.hist(res, bins=np.linspace(-lim, lim, 121), color='#1D9E75', label=f'fit voxels ({res.size})')
    axh.set_yscale('log')
    axh.set_xlabel('residual: assigned minimum - field')
    axh.set_ylabel('voxels')
    axh.set_title(f'all {res.size} fit voxels ({100 * np.mean(y_glob != y):.1f}% on their second minimum)')
    axh.legend(fontsize=8)
    st = diag.get('settings', {})
    fig.suptitle(title or ('B1 smooth field fit: ' + ', '.join(f'{k}={v}' for k, v in st.items())), fontsize=11)
    if handles:
        fig.legend(handles, labels, loc='lower center', ncol=len(labels), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    if savepath is not None:
        fig.savefig(savepath, dpi=150)
        print(f'saved B1 fit distribution plot: {savepath}')
    if show:
        plt.show()
    return fig


def _smooth_field_select(C, iR2, B1g, R2g, mask, ne, field_kwargs=None, plot_idx=None, diag=None,
                         verbose=False):
    """Smooth-field B1 selection of the dictionary-based initialisation (Section 2.1.4, Appendix A2).

    C : (nVox, nB1) dictionary-matching cost c_k of each voxel at each B1 (minimised over R2), voxels in
    mask[mask] order; iR2 : index of that best R2.

    The B1 field is a concave second-degree polynomial (3D Legendre basis, 10 coefficients, coordinates
    rescaled to [-1, 1] over the mask bounding box; Eqs. 31-38), fitted to the fit voxels (mask, or
    fit_mask & mask, eroded by `erode` voxels) by branch assignment (Eq. 15, Algorithm 1): each fit voxel
    has two candidates, the two deepest local minima of its cost profile (minima closer than 0.05 merged;
    a grid end counts when the profile still falls there; a single minimum -> both candidates equal).
    The starting field is the concave least-squares fit to the global minima plus the centre-bright term
    0.5 (1 - x^2 - y^2 - z^2), shifted to zero mean over the fit voxels; then each voxel takes the candidate
    nearest to the field and the field is refitted, until no voxel changes candidate (max 100 rounds).
    Every voxel then takes B1 = field (nearest grid point) and its own best R2 there.

    field_kwargs (defaults): fit_mask [None], erode [3], n_fit_max [200000] voxels used for the fit, seed [0]

    Returns B1 (nVox,), R2 (nVox,), B1 index (nVox,), free B1 (global minimum per voxel)."""
    from scipy.ndimage import binary_erosion, binary_fill_holes
    fk = dict(fit_mask=None, erode=3, n_fit_max=200_000, seed=0)
    unknown = set(field_kwargs or {}) - set(fk)
    if unknown:
        raise ValueError(f"smooth field: unknown field_kwargs {sorted(unknown)} (valid: {sorted(fk)})")
    fk.update(field_kwargs or {})
    dev, dt = C.device, C.dtype
    nB = B1g.numel()

    m_np = mask.detach().cpu().numpy().astype(bool)
    fm = binary_fill_holes(m_np)
    if fk['fit_mask'] is not None:
        f0 = fk['fit_mask']
        f0 = f0.detach().cpu().numpy() if tc.is_tensor(f0) else np.asarray(f0)
        fm = fm & f0.astype(bool).reshape(m_np.shape)
    if fk['erode'] > 0:
        fm = binary_erosion(fm, iterations=int(fk['erode']))
    fm &= m_np
    n_fit = int(fm.sum())
    fit_vox = np.flatnonzero(fm[m_np])                       # fit voxels, in mask[mask] order
    del fm

    finite = tc.ones(C.shape[0], dtype=tc.bool, device=dev)  # (nVox,) voxels with a usable cost curve
    for j in range(C.shape[1]):                              # column by column: no full-size temporary
        finite &= tc.isfinite(C[:, j])
    n_bad = int((~finite).sum())
    if n_bad:
        fit_vox = fit_vox[finite.cpu().numpy()[fit_vox]]     # polynomial fit only on usable voxels
        if verbose:
            print(f'smooth field: {n_bad} voxels ({100 * n_bad / finite.numel():.2f}%) have non-finite costs '
                  f'(e.g. zero signal); excluded from the fit, they keep their own minimum')

    cmin, idx_free = C.min(dim=1)
    b1_free = B1g[idx_free]
    scale = float(ne) / float((cmin.double() ** 2).nanmedian().clamp_min(1e-20))
    del cmin
    _empty_cache(C.device)

    p = int(plot_idx) if (plot_idx is not None and diag is not None) else None

    def curve_minima():
        """Global minimum (grid index) of each cost profile and its second deepest local minimum (minima
        closer than 0.05 in B1 merged, the deeper one kept; a grid end counts as a minimum when the curve
        still falls there); -1 where the curve has a single minimum. Returns (idx, idx2)."""
        nV = C.shape[0]
        sb = max(1, int(round(0.05 / float((B1g[1:] - B1g[:-1]).abs().median()))))
        inf_ = float('inf')
        v1 = tc.full((nV,), inf_, device=dev, dtype=dt); i1 = tc.full((nV,), -1, device=dev, dtype=tc.long)
        v2 = tc.full((nV,), inf_, device=dev, dtype=dt); i2 = tc.full((nV,), -1, device=dev, dtype=tc.long)
        cv = tc.full((nV,), inf_, device=dev, dtype=dt); ci = tc.full((nV,), -1, device=dev, dtype=tc.long)
        cl = tc.full((nV,), -10 ** 6, device=dev, dtype=tc.long)
        p_1 = p_2 = None

        def _push(m, val, ix):                      # cluster (val, ix) into the top two where m
            a = m & (val < v1)
            b = m & ~a & (val < v2)
            v2.copy_(tc.where(a, v1, tc.where(b, val, v2)))
            i2.copy_(tc.where(a, i1, tc.where(b, ix, i2)))
            v1.copy_(tc.where(a, val, v1))
            i1.copy_(tc.where(a, ix, i1))

        def _add_min(m, val, j_):                   # local minimum at grid index j_ where m
            jt = tc.full_like(cl, j_)
            same = m & (jt - cl <= sb)
            new = m & ~same
            _push(new & (ci >= 0), cv, ci)          # close the previous cluster
            upd = (same & (val < cv)) | new
            cv.copy_(tc.where(upd, val, cv))
            ci.copy_(tc.where(upd, jt, ci))
            cl.copy_(tc.where(m, jt, cl))

        prog = _Progress(nB, 'B1 candidate minima', verbose=verbose, device=C.device)
        best = tc.full((C.shape[0],), float('inf'), device=dev, dtype=dt)
        idx = tc.zeros(C.shape[0], device=dev, dtype=tc.long)
        for j in range(nB):
            pj = tc.nan_to_num(C[:, j].pow(2), nan=float('inf'))
            pu = tc.where(tc.isfinite(pj), pj, tc.full_like(pj, float('inf')))
            if j == 1:
                _add_min(p_1 <= pu, p_1, 0)
            elif j >= 2:
                _add_min((p_1 < p_2) & (p_1 <= pu), p_1, j - 1)
            p_2, p_1 = p_1, pu
            better = pj < best
            best = tc.where(better, pj, best)
            idx = tc.where(better, tc.full_like(idx, j), idx)
            del pj, better
            prog.update()
        _add_min(p_1 < p_2, p_1, nB - 1)
        _push(ci >= 0, cv, ci)
        idx2 = tc.where(tc.isfinite(v2) & (i2 >= 0), i2, tc.full_like(i2, -1))
        none = ~tc.isfinite(best)                   # unusable cost curve -> own minimum
        if none.any():
            idx[none] = idx_free[none]
        del best
        return idx, idx2

    idx, idx2_all = curve_minima()
    b_glob = B1g[idx]
    flat_mask = np.flatnonzero(m_np)
    nz = [np.flatnonzero(m_np.any(axis=tuple(q for q in range(3) if q != a_))) for a_ in range(3)]
    lo = tc.tensor([n_[0] for n_ in nz], device=dev, dtype=tc.float64)
    hi = tc.tensor([n_[-1] for n_ in nz], device=dev, dtype=tc.float64)

    def basis(ii):
        zyx = tc.as_tensor(np.stack(np.unravel_index(flat_mask[ii], m_np.shape), 1), device=dev,
                           dtype=tc.float64)
        return _legendre_basis_3d(2. * (zyx - lo) / (hi - lo).clamp_min(1.) - 1., 2)[0]

    rng = np.random.default_rng(int(fk['seed']))
    sel = fit_vox if fit_vox.size <= int(fk['n_fit_max']) else \
        np.sort(rng.choice(fit_vox, int(fk['n_fit_max']), replace=False))
    if sel.size < 50:
        raise ValueError(f"smooth field: only {sel.size} fit voxels for the polynomial")
    A = basis(sel)
    sel_t = tc.as_tensor(sel, device=dev)
    y0 = b_glob[sel_t].double()                     # global minima of the fit voxels (candidate b_1)

    terms2 = _legendre_basis_3d(tc.zeros(1, 3, dtype=tc.float64), 2)[1]
    n_concave = [0, 0]                              # (fits, fits where the constraint was active)

    def fit_coef(Ak, yk):
        """Best concave (centre-bright) quadratic in the least-squares sense (Eq. 36)."""
        Ak, yk = Ak.cpu(), yk.cpu()
        c = tc.linalg.lstsq(Ak, yk[:, None]).solution[:, 0]
        nr = float(Ak.shape[0])
        c_np, act = _concave_quadratic_fit((Ak.T @ Ak).numpy() / nr, (Ak.T @ yk).numpy() / nr,
                                           c.numpy(), terms2)
        c = tc.as_tensor(c_np, dtype=c.dtype)
        n_concave[0] += 1
        n_concave[1] += int(act)
        return c.to(dev)

    def eval_poly(coef):
        out = tc.empty(C.shape[0], device=dev, dtype=dt)
        for a_ in range(0, C.shape[0], 2 ** 18):
            ii = np.arange(a_, min(a_ + 2 ** 18, C.shape[0]))
            out[a_:a_ + ii.size] = (basis(ii) @ coef).to(dt)
        return out.clamp(B1g[0], B1g[-1])

    # branch-assignment fit (two candidates per voxel)
    i2s = idx2_all[sel_t]
    b_alt = tc.where(i2s >= 0, B1g[i2s.clamp_min(0)], B1g[idx[sel_t]]).double()   # candidate b_2
    del idx2_all
    del i2s

    def branch_run(coef_start):
        """Assign / refit from the starting field until no voxel changes candidate (Algorithm 1, lines 2-8).
        Returns coef, y, history, converged, cost = mean_v min_k (b_vk - p(x_v))^2."""
        cf, yy, hist, ok = coef_start, None, [], False
        for _ in range(100):
            pr_ = A @ cf
            y_new_ = tc.where((y0 - pr_).abs() <= (b_alt - pr_).abs(), y0, b_alt)
            n_sw_ = sel.size if yy is None else int((y_new_ != yy).sum())
            hist.append(n_sw_)
            if yy is not None and n_sw_ == 0:
                ok = True
                break
            yy = y_new_
            cf = fit_coef(A, yy)
        pr_ = A @ cf
        cost_ = float(tc.minimum((y0 - pr_) ** 2, (b_alt - pr_) ** 2).mean())
        return cf, yy, hist, ok, cost_

    # starting field (Algorithm 1, line 1): concave least-squares fit to the global minima, which can be
    # nearly flat (the global minima lie on both branches), plus the concave centre-bright term
    # 0.5 * (1 - x^2 - y^2 - z^2) on the [-1, 1] box coordinates (= -(1/3) (P2(x) + P2(y) + P2(z)) + const),
    # shifted to zero mean over the fit voxels
    coef_ls = fit_coef(A, y0)
    bump = tc.zeros_like(coef_ls)
    bump[[terms2.index(t) for t in ((2, 0, 0), (0, 2, 0), (0, 0, 2))]] = -2. / 3.
    bump[terms2.index((0, 0, 0))] = -float((A @ bump).mean())
    coef, y, branch_hist, conv, cost_b = branch_run(coef_ls + 0.5 * bump)
    del coef_ls, bump
    if isinstance(_FIELD_FIT_DIAG, dict):          # data for plot_smooth_field_distribution (show_distribution)
        _FIELD_FIT_DIAG.update(
            shape=tuple(m_np.shape), vox=flat_mask[sel], b_assigned=y.cpu().numpy(), b_global=y0.cpu().numpy(),
            b_other=tc.where(y == y0, b_alt, y0).cpu().numpy(),
            fit=(A @ coef).cpu().numpy(),
            b_free=b1_free[sel_t].double().cpu().numpy(), lo=lo.cpu().numpy(), hi=hi.cpu().numpy(),
            coef=coef.cpu().numpy(), degree=2,
            settings=dict(erode=int(fk['erode']), refits=len(branch_hist) - 1))
    poly = eval_poly(coef)                          # B1 = field, nearest grid point
    i_ = tc.searchsorted(B1g, poly.contiguous()).clamp(1, nB - 1)
    idx = tc.where((poly - B1g[i_ - 1]).abs() <= (B1g[i_] - poly).abs(), i_ - 1, i_)
    changed = float((B1g[idx] != b_glob).float().mean())
    rng_ = (float(poly.min()), float(poly.max()))
    b1 = B1g[idx]
    r2 = R2g[iR2.gather(1, idx[:, None]).long()[:, 0]]
    if p is not None:
        data = (scale * C[p].double() ** 2).cpu().numpy()
        diag.update(B1=B1g.detach().cpu().numpy(), data=data, idx=int(idx[p]))
    if verbose:
        print(f"smooth field: {n_fit} fit voxels ({100 * n_fit / max(int(m_np.sum()), 1):.1f}% of the mask); "
              f"concave second-degree field fitted on {sel.size} voxels, branch fit ({len(branch_hist) - 1} refits; "
              f"concave constraint active in {n_concave[1]} of {n_concave[0]} fits); field range "
              f"{rng_[0]:.3f}..{rng_[1]:.3f}; B1 = field; B1 changed w.r.t. the global minimum in "
              f"{100 * changed:.1f}% of voxels")
    return b1, r2, idx, b1_free


def dictionary_matching_smooth_b1(sr_img0, mask3d, ftype='ls', sepg=True,
                                     slice_thickness_ratio=1.2, discard_first_TE=False, estimateB1=True,
                                     batch_size=250, tb=4.0,
                                     plot_idx=None, plot_kwargs=None, field_kwargs=None, verbose=False):
    """Same dictionary, preprocessing and normalisation as dictionary_matching, with the
    B1 selected by the smooth-field method of the paper (Section 2.1.4, Appendix A2): cost profiles c_k
    (min over R2) of all voxels, then _smooth_field_select with field_kwargs (concave second-degree Legendre
    field, branch assignment). sr_img0: (Ns_masked, numEchoes), voxels in mask3d[mask3d] order.

    field_kwargs : options of _smooth_field_select (fit_mask, erode, n_fit_max, seed)

    Returns R2_hat, B1_hat, B1_idx_hat, b1ref_idx, B1_values, wGamma."""
    device = sr_img0.device
    numEchoes = sr_img0.shape[1]          # before discarding the first echo, as in the original
    par_dict, wGamma, B1_values, R2_values, b1ref_idx = load_sepg_dictionary(
        device, ftype=ftype, slice_thickness_ratio=slice_thickness_ratio,
        numEchoes=numEchoes, tb=tb, sepg=sepg, discard_first_TE=discard_first_TE,
        estimateB1=estimateB1)

    if discard_first_TE:
        sr_img0 = sr_img0[:, 1:]
    Ne = sr_img0.shape[1]
    d = par_dict[0, :, :, :Ne]                                        # [NdR2, NdB1, Ne]
    d = d / tc.linalg.vector_norm(d, dim=-1, keepdim=True)
    s_all = sr_img0 / tc.linalg.vector_norm(sr_img0, dim=1, keepdim=True)

    # Preallocated outputs (no list + tc.cat double copy); R2 indices stored as int16/int32 (iR2 may be any
    # integer dtype downstream). Same numbers as _match_cost: float64 unit vectors, ||d - s||.
    nvox, NdR2, NdB1 = s_all.shape[0], d.shape[0], d.shape[1]
    idt = tc.int16 if NdR2 < 2 ** 15 else tc.int32
    C = tc.empty((nvox, NdB1), device=device, dtype=s_all.dtype)
    I = tc.empty((nvox, NdB1), device=device, dtype=idt)
    d64 = d.double()
    d64 = d64 / tc.linalg.vector_norm(d64, dim=-1, keepdim=True).clamp_min(1e-300)
    prog = _Progress((nvox + batch_size - 1) // batch_size, f'matching {nvox} voxels x {NdR2 * NdB1} atoms',
                     verbose=verbose, device=s_all.device)
    for a in range(0, nvox, batch_size):
        s64 = s_all[a:a + batch_size].double()
        s64 = tc.nan_to_num(s64, nan=0., posinf=0., neginf=0.)
        s64 = s64 / tc.linalg.vector_norm(s64, dim=-1, keepdim=True).clamp_min(1e-300)   # all-zero -> cost sqrt(2)
        inner = tc.einsum('rbe,ne->nrb', d64, s64)                    # [batch, NdR2, NdB1]
        best, r2_idx_b1 = inner.max(dim=1)                            # max <d,s> == min ||d - s||
        C[a:a + batch_size] = tc.sqrt(tc.clamp(2. - 2. * best, min=0.)).to(C.dtype)
        I[a:a + batch_size] = r2_idx_b1.to(idt)
        del inner, best, r2_idx_b1, s64
        prog.update()
    del d64
    _empty_cache(s_all.device)

    mask = tc.as_tensor(np.asarray(mask3d) if not tc.is_tensor(mask3d) else mask3d, device=C.device).bool()
    B1g = tc.as_tensor(B1_values[:, 0], device=C.device, dtype=C.dtype).reshape(-1)
    R2g = tc.as_tensor(R2_values[:, 0], device=C.device, dtype=C.dtype).reshape(-1)
    diag = {} if plot_idx is not None else None
    _, R2_hat, B1_idx_hat, _ = _smooth_field_select(C, I, B1g, R2g, mask, Ne, field_kwargs=field_kwargs,
                                                    plot_idx=plot_idx, diag=diag, verbose=verbose)
    B1_hat = B1_values[B1_idx_hat, 0]
    if plot_idx is not None:
        sv = s_all[int(plot_idx)]
        cost_map = _match_cost(d, sv[None])[0]                          # [NdR2, NdB1]
        plot_cost_components(cost_map, B1_values[:, 0], R2_values[:, 0], diag, **(plot_kwargs or {}))
    return R2_hat, B1_hat, B1_idx_hat, b1ref_idx, B1_values, wGamma


def dictionary_initialization(sr_img, deltaTE, nonzeromask, ftype='ls', slice_thickness_ratio=1.2, smooth_b1=False,
                          tb=4.0, sepg=True, discard_first_TE=False, estimateB1=True, dtype=tc.float32,
                          plot_voxel=None, plot_kwargs=None, field_kwargs=None):
    """Dictionary-based initialisation (Section 2.1.4).
       smooth_b1    : True -> B1 from the smooth concave field (dictionary_matching_smooth_b1, as in the
                      paper); False -> direct matching: global minimum of each voxel (no regularisation)
       field_kwargs : options of the smooth field (see _smooth_field_select)
       plot_voxel   : 3D coordinate (e.g. (82, 91, 23)) of a voxel whose cost space is plotted; None = no plot
       plot_kwargs  : extra keyword arguments for the plot (T2_lim, true, fname)"""
    numEchoes = sr_img.shape[0]
    hr_dim = sr_img.shape[1:]
    device = sr_img.device

    m_flat = tc.as_tensor(nonzeromask, device=device).ravel().bool()
    sr_img0 = sr_img.reshape((numEchoes, -1)).T[m_flat, :]                # (Ns_masked, numEchoes)

    # 3D voxel coordinate -> position among the masked voxels (mask[mask] order)
    plot_idx = None
    if plot_voxel is not None:
        flat = int(np.ravel_multi_index(tuple(int(v) for v in plot_voxel), tuple(hr_dim)))
        if not bool(m_flat[flat]):
            raise ValueError(f'voxel {tuple(plot_voxel)} is outside the mask')
        plot_idx = int(m_flat[:flat].sum().item())

    if smooth_b1 and sepg and estimateB1:
        mask3d = m_flat.reshape(hr_dim)
        R2_hat, B1_hat, B1_hat_idx, b1ref_idx, B1_values, wGamma = dictionary_matching_smooth_b1(
            sr_img0, mask3d, ftype=ftype, tb=tb, slice_thickness_ratio=slice_thickness_ratio,
            sepg=sepg, 
            discard_first_TE=discard_first_TE, estimateB1=estimateB1, 
            verbose=True, 
            
            
            plot_idx=plot_idx,
            plot_kwargs=plot_kwargs, field_kwargs=field_kwargs)

    else:
        out = dictionary_matching(sr_img0, ftype=ftype, tb=tb, slice_thickness_ratio=slice_thickness_ratio, 
                                        sepg=sepg, 
                                        discard_first_TE=discard_first_TE, estimateB1=estimateB1,
                                        
                                        plot_idx=plot_idx, plot_kwargs=plot_kwargs)
        R2_hat, B1_hat, B1_hat_idx, b1ref_idx, B1_values, wGamma = out

    PD_hat = pd_least_squares(R2_hat, sr_img0, deltaTE, numEchoes, wGamma, B1_hat_idx, dtype=dtype,
                                          sepg=sepg, discard_first_TE=discard_first_TE, estimateB1=estimateB1)
    PD_init, R2_init, B1_init, B1_idx = recompose_initialization_maps(hr_dim, PD_hat, R2_hat, B1_hat, B1_hat_idx,
                                                                      b1ref_idx, m_flat, sepg=sepg,
                                                                      estimateB1=estimateB1, dtype=dtype)
    PD_init = PD_init.reshape(tuple(hr_dim))
    R2_init = R2_init.reshape(tuple(hr_dim))
    
    if sepg:
        B1_init = B1_init.reshape(tuple(hr_dim))
    else:
        B1_init = None

    return PD_init, R2_init, B1_init, B1_idx, wGamma


def _profile_minima(profile, n=2, min_sep=0.02, b1=None):
    """Indices of the n deepest local minima of a 1D profile (endpoints included),
    at least `min_sep` apart in B1. Plateaus count once."""
    p = np.asarray(profile, dtype=float)
    m = len(p)
    cand = []
    for j in range(m):
        left = p[j - 1] if j > 0 else np.inf
        right = p[j + 1] if j < m - 1 else np.inf
        if p[j] < left and p[j] <= right:
            cand.append(j)
    cand.sort(key=lambda j: p[j])
    x = np.arange(m, dtype=float) if b1 is None else np.asarray(b1, dtype=float)
    chosen = []
    for j in cand:
        if all(abs(x[j] - x[k]) >= min_sep for k in chosen):
            chosen.append(j)
        if len(chosen) == n:
            break
    return sorted(chosen, key=lambda j: x[j])
 
 
def plot_cost_components(cost_map, B1_values, R2_values, diag, R2_lim=(0., 0.033), T2_lim=None, true=None, fname='default', show=True,
                          highlight_minima=True, n_minima=2, minima_min_sep=0.02,
                          ylim_B='p90', R2_log=False, profile_mode='ck', ylim_B_pad=0.0025, path_color='k', show_min_R2_lines=False, **unused):
    """Cost map of one voxel over (B1, R2) (A) and its profile along B1 (B).

    cost_map : [NdR2, NdB1] matching cost of the voxel
    R2_values: dictionary R2 grid in 1/ms (plotted in 1/ms)
    diag     : dict filled by _smooth_field_select; only the data term ('data', and 'data_raw' if
               present) is used.
    Panel B (profile_mode='ck', default): the cost profile c_k(B1+) = min over R2 of the matching cost
    ||s/||s|| - d|| plotted in panel A, i.e. the same quantity and units as panel A (as defined in the paper).
    profile_mode='noise': previous behaviour, diag['data'] = scale * c_k^2 (scale = Ne / median over voxels
    of the squared best-fit cost), shifted so that its minimum is 0.

    R2_lim           : (min, max) R2 range shown in panel A, in 1/ms (default 0 to 0.033 = 1/30 ms).
    T2_lim           : same range given in T2 [ms] (kept for existing calls; converted to R2).
    true             : ground truth (B1, T2 in ms), as before; drawn at R2 = 1 / T2.
    highlight_minima : mark the n_minima deepest local minima of the voxel's cost profile along B1
                       (min over R2 at each B1) in both panels, draw their R2 levels, and report
                       R2 at each minimum.
    minima_min_sep   : minimum B1 distance between reported minima (avoids picking noise ripples).
    ylim_B           : top of panel B: a number, or 'pXX' for the XX-th percentile of the curves.
    R2_log           : logarithmic R2 axis in panel A (needs R2_lim[0] > 0).
    path_color       : colour of the dotted line in panel A (R2 minimising the cost at each B1+, i.e.
                       where c_k is evaluated); default black.
    show_min_R2_lines: draw horizontal dashed lines at the R2 of each minimum (default False).
    ylim_B_pad       : profile_mode='ck': panel B starts at (lowest c_k) - ylim_B_pad (not below 0).
    Unknown keyword arguments are ignored (with a note).
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    if unused:
        print(f'plot_cost_components: ignoring unknown arguments {sorted(unused)}')
    to = lambda x: x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)
    c = to(cost_map).astype(np.float64)
    b1 = to(B1_values).astype(np.float64).ravel()
    r2 = to(R2_values).astype(np.float64).ravel()            # 1/ms
    keep = np.isfinite(r2) & ((r2 > 0) if R2_log else True)
    if R2_lim is not None:
        keep &= (r2 >= R2_lim[0]) & (r2 <= R2_lim[1])
    if T2_lim is not None:                                    # T2 [ms] -> R2 [1/ms]
        keep &= (r2 >= 1. / T2_lim[1]) & (r2 <= 1. / T2_lim[0])
    o = np.argsort(r2[keep]); r2 = r2[keep][o]; c = c[keep][o]
    ir2 = c.argmin(0)

    if profile_mode == 'ck':
        data = c.min(0)                                   # c_k(B1+): min over R2, same units as panel A
        raw = None
    else:
        data = diag['data'] - diag['data'].min()
        raw = diag['data_raw'] - diag['data_raw'].min() if 'data_raw' in diag else None

    # ---- the minima of the voxel's own cost profile along B1 ----
    minima, summary = [], None
    if highlight_minima:
        profile = c.min(0)                                # best cost over R2 at each B1
        minima = _profile_minima(profile, n=n_minima, min_sep=minima_min_sep, b1=b1)
        if len(minima) >= 2:
            r2_min = np.array([r2[ir2[j]] for j in minima])
            # dictionary R2 step at each minimum (neighbouring grid entry)
            steps = []
            for j in minima:
                k = ir2[j]
                nb = [abs(r2[k + d] - r2[k]) for d in (-1, 1) if 0 <= k + d < len(r2)]
                steps.append(min(nb) if nb else np.nan)
            d_r2 = r2_min.max() - r2_min.min()
            summary = dict(idx=minima, B1=b1[minima], R2=r2_min,
                           dR2=d_r2, dR2_rel=100 * d_r2 / r2_min.mean(),
                           grid_step=float(np.nanmax(steps)))
        elif len(minima) == 1:
            print('plot_cost_components: only one local minimum along B1 (e.g. B1 constrained to <= 1).')

    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 9,
                         'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                         'legend.fontsize': 8, 'pdf.fonttype': 42, 'savefig.dpi': 600})
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(180 / 25.4, 3.3), layout='constrained',
                                   gridspec_kw={'width_ratios': [1.15, 1]})
    mk_gt = dict(marker='x', ms=7, color='#00bfff', mew=1.6, ls='none')
    min_colors = ['#2ca02c', '#ff7f0e', '#9467bd', '#8c564b']
    mk_min = lambda col: dict(marker='D', ms=6, mfc=col, mec='white', mew=0.8, ls='none', zorder=5)
    unit = r'ms$^{-1}$'

    vmin = max(c.min(), 1e-6)
    pm = axA.pcolormesh(b1, r2, c, cmap='magma_r', shading='nearest', norm=LogNorm(vmin=vmin, vmax=c.max()),
                        rasterized=True)
    axA.contour(b1, r2, c, levels=np.geomspace(vmin, c.max(), 7)[1:-1], colors='white', linewidths=0.5, alpha=0.7)
    # path of the R2 that minimises the cost at each B1+: c_k(B1+) is the cost along this line
    path, = axA.plot(b1, r2[ir2], color=path_color, lw=1.0, ls=':', alpha=0.9,
                     label=r'best $R_2$ at each $B_1^+$')
    if true is not None:
        axA.plot(true[0], 1. / true[1], **mk_gt)

    if summary is not None:
        for n, j in enumerate(summary['idx']):
            col = min_colors[n % len(min_colors)]
            if show_min_R2_lines:
                axA.axhline(summary['R2'][n], color=col, lw=0.9, ls='--', alpha=0.9)
            axA.plot(b1[j], summary['R2'][n], **mk_min(col))
        # summary box, inside panel A (top left)
        txt = ("local minima along $B_1^+$:\n"
               + '\n'.join(f"$B_1^+$={B:.2f}: $R_2$={R:.4f} {unit}"
                           for B, R in zip(summary['B1'], summary['R2'])))
        axA.text(0.02, 0.98, txt, transform=axA.transAxes, ha='left', va='top', fontsize=7,
                 color='white', linespacing=1.3,
                 bbox=dict(boxstyle='round,pad=0.3', fc='black', ec='none', alpha=0.55))

    axA.set_xlabel(r'$B_1^+$'); axA.set_ylabel(rf'$R_2$ [{unit}]')
    if R2_log:
        axA.set_yscale('log')
        yt = [v for v in (5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2) if r2.min() <= v <= r2.max()]
        axA.set_yticks(yt)
        axA.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        axA.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    axA.set_ylim(*(R2_lim if (R2_lim is not None and not R2_log) else (r2.min(), r2.max())))
    fig.colorbar(pm, ax=axA, pad=0.02).set_label('cost')

    if raw is not None:
        axB.plot(b1, raw, color='0.6', lw=1.0, label='cost (voxel only)')
        axB.plot(b1, data, color='k', lw=1.4, label='cost (smoothed landscape)')
    else:
        axB.plot(b1, data, color='k', lw=1.4,
                 label=(r'$c_k(B_1^+)$ (min over $R_2$)' if profile_mode == 'ck' else r'cost (min over $R_2$)'))
    base = raw if raw is not None else data
    if summary is not None:
        for n, j in enumerate(summary['idx']):
            col = min_colors[n % len(min_colors)]
            axB.axvline(b1[j], color=col, lw=0.9, ls='--', alpha=0.8)
            axB.plot(b1[j], base[j], **mk_min(col),
                     label=rf"minimum {n + 1}{' (global)' if j == int(np.argmin(base)) else ''}: $B_1^+$={summary['B1'][n]:.2f}, $R_2$={summary['R2'][n]:.4f} {unit}")
    if true is not None:
        axB.axvline(true[0], color='#00bfff', lw=1.0, ls='-.', label=rf'GT: $B_1^+$={true[0]:.2f}')

    # y range of panel B: explicit value, percentile of the curves (e.g. ylim_B='p90'), or default
    if isinstance(ylim_B, str) and ylim_B.startswith('p'):
        top = np.percentile(base, float(ylim_B[1:]))
    elif ylim_B is not None:
        top = float(ylim_B)
    else:
        top = np.percentile(base, 60)
    if profile_mode == 'ck':
        # bottom just below the lowest minimum (no empty band down to 0)
        axB.set_ylim(max(0., float(np.min(base)) - ylim_B_pad), top)
    else:
        axB.set_ylim(-0.05 * top, top)

    axB.set_xlim(b1.min(), b1.max())
    axB.set_xlabel(r'$B_1^+$')
    axB.set_ylabel(r'$c_k(B_1^+)$' if profile_mode == 'ck' else 'cost (noise units, min = 0)')
    axB.spines[['top', 'right']].set_visible(False)
    axB.grid(True, lw=0.4, color='0.88')
    h, l = axB.get_legend_handles_labels()
    h, l = h + [path], l + [path.get_label()]
    # order: minima first, then GT (if any), then the cost curve(s)
    rank = lambda lab: 0 if lab.startswith('minimum') else (1 if lab.startswith('GT') else (3 if lab.startswith('best') else 2))
    order = sorted(range(len(l)), key=lambda i: (rank(l[i]), i))
    h, l = [h[i] for i in order], [l[i] for i in order]
    fig.legend(h, l, frameon=False, loc='outside lower center', ncol=len(h), columnspacing=1.2)
    for ax, lab in zip((axA, axB), 'AB'):
        ax.text(-0.02, 1.03, lab, transform=ax.transAxes, fontsize=12, fontweight='bold', ha='right', va='bottom')
    if summary is not None:
        print('plot_cost_components minima: ' + ', '.join(
            f"B1={B:.3f} R2={R:.5f} 1/ms" for B, R in zip(summary['B1'], summary['R2'])))
    if fname == 'default':                          # <figures_dir>/cost.pdf/.png; fname=None: not saved
        fname = os.path.join(get_paths()['figures_dir'], 'cost')
    if fname is not None:
        for ext in ('pdf', 'png'):
            fig.savefig(f'{fname}.{ext}', bbox_inches='tight')
    if show:
        plt.show()
    fig.minima_summary = summary
    return fig

 
def _nearest_idx(grid, v):
    """Index of the nearest grid value for each entry of v (grid: 1D, any order)."""
    g, order = tc.sort(grid.reshape(-1))
    i = tc.searchsorted(g, v.to(g.dtype).contiguous()).clamp(1, g.numel() - 1)
    left = (v - g[i - 1]).abs() <= (g[i] - v).abs()
    return order[tc.where(left, i - 1, i)]


def _hr_echo_images(tilde_s, opxT, opx, map_to_hr=True, dtype=tc.float32):
    """Echo images on the HR grid used for the matching: normalised back-projection (Eq. 13),
    A^T s / (A^T A 1), summed over the LR images."""
    if not map_to_hr:
        return tilde_s[0]
    if opx is None:
        raise ValueError('opx (forward operator) is required for the normalised back-projection')
    opxT_tildes = opxT(tilde_s)
    numAngles, numEchoes = opxT_tildes.shape[:2]
    hr_dim = opxT_tildes.shape[2:]
    u = tc.ones((numAngles, numEchoes, *hr_dim), dtype=dtype, device=tilde_s.device)
    sensitivity_map = opxT(opx(u)).sum(dim=0)
    return opxT_tildes.sum(dim=0) / sensitivity_map


def dictionary_fit_residual(sr_img, nonzeromask, R2_map, B1_map=None, tb=4., slice_thickness_ratio=1.2, sepg=True,
                            discard_first_TE=False, estimateB1=True, ftype='ls'):
    """Relative fit residual of the dictionary model at the estimated (R2, B1), per voxel:
        res = || s - a * d || / || s ||,  a = optimal scale (equivalent to the PD fit), d = dictionary atom
            = sqrt(1 - <d_hat, s_hat>^2)
    computed with the dictionary of the given tb, on the echoes used for the matching.
    R2_map, B1_map : (*hr_dim) estimated maps (snapped to the nearest dictionary values); B1_map=None or
                     estimateB1=0 -> the reference B1 of the dictionary.
    Returns res_map (*hr_dim; 0 outside the mask) and res (nVox,) in mask order."""
    numEchoes = sr_img.shape[0]
    hr_dim = tuple(sr_img.shape[1:])
    device = sr_img.device
    m_flat = tc.as_tensor(nonzeromask, device=device).ravel().bool()
    s = sr_img.reshape((numEchoes, -1)).T[m_flat, :]
    par_dict, wGamma, B1_values, R2_values, b1ref_idx = load_sepg_dictionary(
        device, slice_thickness_ratio=slice_thickness_ratio, numEchoes=numEchoes, tb=tb,
        sepg=sepg, discard_first_TE=discard_first_TE, estimateB1=estimateB1, ftype=ftype,
        )
    
    if discard_first_TE:
        s = s[:, 1:]
    Ne = s.shape[1]
    d = par_dict[0, ..., :Ne]                                               # [NdR2, NdB1, Ne]
    d = d / tc.linalg.vector_norm(d, dim=-1, keepdim=True)
    r2_vox = tc.as_tensor(R2_map, device=device).reshape(-1)[m_flat].to(R2_values.dtype)
    ir = _nearest_idx(R2_values[:, 0], r2_vox)
    if estimateB1 and B1_map is not None and d.shape[1] > 1:
        b1_vox = tc.as_tensor(B1_map, device=device).reshape(-1)[m_flat].to(B1_values.dtype)
        ib = _nearest_idx(B1_values[:, 0], b1_vox)
    else:
        ib = tc.full_like(ir, int(b1ref_idx) if d.shape[1] > 1 else 0)
    atoms = d[ir, ib, :]
    sn = s / tc.linalg.vector_norm(s, dim=1, keepdim=True).clamp_min(1e-20)
    c = (sn.double() * atoms.double()).sum(dim=1)
    res = tc.sqrt(tc.clamp(1. - c ** 2, min=0.)).to(sn.dtype)
    res_map = tc.zeros(int(np.prod(hr_dim)), device=device, dtype=res.dtype)
    res_map[m_flat] = res
    return res_map.reshape(hr_dim), res


def _largest_component(m):
    lab, n = ndi.label(m)
    if n <= 1:
        return m
    sizes = np.bincount(lab.ravel())[1:]
    return lab == (np.argmax(sizes) + 1)


def _fill_mask(mask, closing_radius=3):
    """Single solid mask: largest component, closed with a ball of radius
    `closing_radius` (voxels), holes filled in 3D and slice-wise along each axis."""
    device = mask.device if tc.is_tensor(mask) else None
    m = (mask.detach().cpu().numpy() if tc.is_tensor(mask) else np.asarray(mask)).astype(bool)
    if not m.any():
        return tc.as_tensor(m, device=device)

    m = _largest_component(m)

    if closing_radius > 0:
        r = int(closing_radius)
        z, y, x = np.ogrid[-r:r + 1, -r:r + 1, -r:r + 1]
        ball = (x**2 + y**2 + z**2) <= r**2
        p = r + 1                                   # pad so the FOV border is not eroded
        m = ndi.binary_closing(np.pad(m, p), structure=ball)[p:-p, p:-p, p:-p]

    m = ndi.binary_fill_holes(m)                    # fully enclosed 3D cavities
    for ax in range(3):                             # cavities open towards the FOV border in 3D
        m = np.moveaxis(
            np.stack([ndi.binary_fill_holes(s) for s in np.moveaxis(m, ax, 0)]), 0, ax)

    m = _largest_component(m)
    return tc.as_tensor(m, device=device)

def dictionary_estimation(tilde_s, opxT, deltaTE, slice_thickness_ratio=1.2, apply_smoothing=False,
                          ftype='ls', 
                          augmentation_mask=None, opx=None, map_to_hr=True,
                          tb=4.0, sepg=True, estimateB1=True, B1_values=None, nonzeromask=None, discard_first_TE=False,
                          T_r2w=None, savefolder=None, force_recon=False, plot_voxel=None,
                          plot_kwargs=None, wm_mask=None, gm_mask=None, fill_mask=True, fill_closing_radius=3,
                          tb_select_stat='mean', field_kwargs=None, show_distribution=False, operator_builder=None,
                          dtype=tc.float32):
    """apply_smoothing : True -> B1 from the smooth concave field fitted to the cost profiles (paper, Section 2.1.4;
                         options in field_kwargs); False -> direct matching: global minimum of each voxel's
                         cost (no regularisation)
       plot_voxel      : 3D coordinate of a voxel whose cost space is plotted (the matching must run,
                         i.e. force_recon=1 or no saved estimates); None = no plot
       plot_kwargs     : extra keyword arguments for the plot (T2_lim, true, fname)
       field_kwargs    : options of the smooth field (fit_mask, erode, n_fit_max, seed; see
                         _smooth_field_select) [a fit_mask given here is filled like
                         nonzeromask when fill_mask=True]. If wm_mask / gm_mask are given and field_kwargs
                         has no fit_mask, the field is fitted on WM | GM (erode 1).

       tb              : time-bandwidth product of the slice profile (dictionary). A list, e.g. [2, 3, 4, 5],
                         runs the whole estimation once per tb (each cached in savefolder/tb_<tb>), computes the
                         relative fit residual ||s - model|| / ||s|| per voxel at the estimated maps
                         (dictionary_fit_residual) and picks the tb with the lowest residual (see below).
       operator_builder : with a list of tb: callable tb -> (opx, opxT) that builds the super-resolution operator
                         A of the LR image(s) with the slice profile of that tb, so that the through-plane profile
                         of D(eta) (and hence the back-projection) matches the dictionary of each candidate. None:
                         the given opx / opxT are used for every tb (slice profile of D(eta) fixed).
       wm_mask, gm_mask : optional WM / GM masks on the HR grid (bool, same shape as the maps). With a list
                         of tb, the residual is summarised (mean and median) within WM, GM and WM+GM, and the
                         tb with the lowest tb_select_stat ('mean' or 'median') in WM+GM is selected. Without
                         masks: the whole matching mask is used.

    show_distribution : True -> display the plot of the polynomial B1 fit (apply_smoothing=True):
                        1D cuts through the fit mask along each axis (assigned and other candidate minima,
                        voxel-wise global minimum, fitted field) and the residual distribution
                        (plot_smooth_field_distribution). The plot is saved as b1_fit_distribution.png in
                        savefolder whenever the matching runs, whatever show_distribution is. When the estimates
                        are loaded from savefolder, the saved plot is shown instead (if it exists).

    Saving: the maps are saved in savefolder as PD0_hat.nii.gz, R20_hat.nii.gz, T20_hat.nii.gz, B1_hat.nii.gz and
    mask_hat.nii.gz (_hat_lr instead of _hat with map_to_hr=False). If they exist they are loaded instead of
    recomputed; force_recon=True recomputes and overwrites them (needed after changing any option).

    Returns PD0_hat, R20_hat, T20_hat, B1_hat, B1_idx_hat, nonzeromask, adj_tilde_r (back-projected echo images).
    If tb is a list: the same 7 outputs for the best tb, plus an 8th output tb_report = dict(best_tb, selected_on,
    stat, per_tb={tb: dict(res_map, WM=dict(mean, median, n), GM=..., 'WM+GM'=...)}) (key 'mask' without
    WM/GM masks)."""
    if isinstance(tb, (list, tuple, np.ndarray)):
        _args = dict(locals())
        _args.pop('_args', None)
        tbs = [float(t) for t in tb]
        _args.pop('operator_builder', None)
        if operator_builder is None:
            adj = _hr_echo_images(tilde_s, opxT, opx, map_to_hr=map_to_hr, dtype=tilde_s.dtype)
        outs, per_tb = {}, {}
        for t in tbs:
            sf = None
            if savefolder is not None:
                sf = os.path.join(savefolder, f'tb_{t:g}')
                os.makedirs(sf, exist_ok=True)
            print(f'===== tb = {t:g} =====')
            ops_t = {}
            if operator_builder is not None:
                # operator with the slice profile of this tb: D(eta) consistent with the dictionary
                opx_t, opxT_t = operator_builder(t)
                ops_t = {'opx': opx_t, 'opxT': opxT_t}
                adj = _hr_echo_images(tilde_s, opxT_t, opx_t, map_to_hr=map_to_hr, dtype=tilde_s.dtype)
            out = dictionary_estimation(**{**_args, **ops_t, 'tb': t, 'savefolder': sf})
            outs[t] = out
            R2_t, B1_t, mask_t = out[1], (out[3] if estimateB1 else None), out[5]
            res_map, res = dictionary_fit_residual(
                adj, mask_t, R2_t, B1_t, tb=t, slice_thickness_ratio=slice_thickness_ratio, sepg=sepg,
                discard_first_TE=discard_first_TE, estimateB1=estimateB1,
                ftype=ftype)            
            mk = tc.as_tensor(mask_t, device=res_map.device).bool()
            regions = {}
            if wm_mask is not None or gm_mask is not None:
                def _m(x):
                    if x is None:
                        return tc.zeros_like(mk)
                    x = x if tc.is_tensor(x) else tc.as_tensor(np.asarray(x))
                    return x.to(res_map.device).reshape(mk.shape).bool() & mk
                wm, gm = _m(wm_mask), _m(gm_mask)
                if wm_mask is not None:
                    regions['WM'] = wm
                if gm_mask is not None:
                    regions['GM'] = gm
                if wm_mask is not None and gm_mask is not None:
                    regions['WM+GM'] = wm | gm
            else:
                regions['mask'] = mk
            per_tb[t] = dict(res_map=res_map)
            for name, rm in regions.items():
                v = res_map[rm]
                per_tb[t][name] = dict(mean=v.mean().item(), median=v.median().item(), n=int(rm.sum()))
        sel = 'WM+GM' if 'WM+GM' in per_tb[tbs[0]] else list(k for k in per_tb[tbs[0]] if k != 'res_map')[0]
        best = min(tbs, key=lambda t: per_tb[t][sel][tb_select_stat])
        names = [k for k in per_tb[tbs[0]] if k != 'res_map']
        print(f'\nrelative residual [%] (mean / median); selection: lowest {tb_select_stat} in {sel}')
        print('   tb  ' + ''.join(f'{n:>20s}' for n in names))
        for t in tbs:
            print(f'{t:5g}  ' + ''.join(f'{100 * per_tb[t][n]["mean"]:10.3f} /{100 * per_tb[t][n]["median"]:7.3f}'
                                        for n in names) + ('   <- best' if t == best else ''))
        return (*outs[best], dict(best_tb=best, selected_on=sel, stat=tb_select_stat, per_tb=per_tb))

    adj_tilde_r = _hr_echo_images(tilde_s, opxT, opx, map_to_hr=map_to_hr, dtype=dtype)

    if nonzeromask is None:
        thr = threshold_otsu(adj_tilde_r[0].cpu().numpy())
        nonzeromask = adj_tilde_r[0] > thr
    else:
        nonzeromask = tc.as_tensor(nonzeromask, device=adj_tilde_r.device).bool()

    if augmentation_mask is not None:
        nonzeromask = nonzeromask | augmentation_mask

    if fill_mask:
        nonzeromask = _fill_mask(nonzeromask, closing_radius=fill_closing_radius).to(adj_tilde_r.device).bool()
        if field_kwargs is not None and field_kwargs.get('fit_mask') is not None:
            # same filling for a user-given fit mask: largest component,
            # closing, holes filled; kept inside the filled nonzeromask
            _fm_in = field_kwargs['fit_mask']
            _fm = _fill_mask(_fm_in, closing_radius=fill_closing_radius).cpu().numpy() \
                & nonzeromask.detach().cpu().numpy().astype(bool)
            field_kwargs = {**field_kwargs, 'fit_mask': _fm}

    if estimateB1 and B1_values is None:
        raise ValueError("B1_values must be provided if estimateB1 is True.")

    device = tilde_s.device
    dtype = tilde_s.dtype
    force_recon = bool(force_recon)         # True / 1: recompute and overwrite the saved maps

    if savefolder is not None:
        os.makedirs(savefolder, exist_ok=True)      # e.g. realization_0/t2spring/global_min
        base = '_hat' if map_to_hr else '_hat_lr'
        reconpath_PD0, reconpath_R20, reconpath_T20, reconpath_B1, reconpath_mask = (
            os.path.join(savefolder, f'{name}{base}.nii.gz') for name in ('PD0', 'R20', 'T20', 'B1', 'mask'))
        dist_png = os.path.join(savefolder, 'b1_fit_distribution.png')
    else:
        reconpath_PD0 = reconpath_R20 = reconpath_T20 = None
        reconpath_B1 = reconpath_mask = None
        dist_png = None

    if T_r2w is None:
        T_r2w = np.eye(4, dtype=np.float32)

    run_matching = (reconpath_PD0 is None or reconpath_mask is None or not os.path.exists(reconpath_PD0)
                    or not os.path.exists(reconpath_mask) or force_recon)

    if plot_voxel is not None and not run_matching:
        print('note: plot_voxel ignored because saved estimates are loaded (set force_recon=1 to plot)')
    if show_distribution and not run_matching:
        # estimates are loaded from savefolder: show the plot saved when they were computed, if any
        if dist_png is not None and os.path.exists(dist_png):
            print(f'show_distribution: estimates loaded, showing the saved plot {dist_png}')
            _img = plt.imread(dist_png)
            _fig = plt.figure(figsize=(_img.shape[1] / 150, _img.shape[0] / 150), dpi=150)
            _ax = _fig.add_axes([0, 0, 1, 1])
            _ax.imshow(_img)
            _ax.axis('off')
            plt.show()
        else:
            print('note: show_distribution: estimates loaded and no saved plot (b1_fit_distribution.png) '
                  'found; set force_recon=1 to recompute and plot')

    if run_matching:

        if (wm_mask is not None or gm_mask is not None) \
                and 'fit_mask' not in (field_kwargs or {}):
            # fit / pool the B1 information on the brain only (WM | GM), not on scalp / skull / FOV edges
            _fm = None
            for _mk in (wm_mask, gm_mask):
                if _mk is not None:
                    _mk = (_mk.detach().cpu().numpy() if tc.is_tensor(_mk) else np.asarray(_mk)).astype(bool)
                    _fm = _mk if _fm is None else (_fm | _mk)
            field_kwargs = {**(field_kwargs or {}), 'fit_mask': _fm, 'erode': (field_kwargs or {}).get('erode', 1)}
            print(f'smooth field: B1 information taken from WM | GM only (eroded by '
                  f"{field_kwargs['erode']} voxel(s))")
        import time as _time
        global _FIELD_FIT_DIAG
        # the fit-distribution plot is always saved (savefolder given), so a later cached run can show it;
        # show_distribution only decides whether it is displayed now
        _dist_possible = bool(apply_smoothing)
        _dist_on = _dist_possible and (bool(show_distribution) or savefolder is not None)
        if show_distribution and not _dist_possible:
            print("note: show_distribution needs apply_smoothing=True")
        _FIELD_FIT_DIAG = {} if _dist_on else None
        _t_init = _time.time()
        PD0_hat, R20_hat, B1_hat, B1_idx_hat, _ = dictionary_initialization(
            adj_tilde_r, deltaTE, nonzeromask, ftype=ftype, 
            smooth_b1=apply_smoothing, 
            tb=tb, slice_thickness_ratio=slice_thickness_ratio, dtype=dtype, sepg=sepg, estimateB1=estimateB1,
            discard_first_TE=discard_first_TE, 
            
            
            plot_voxel=plot_voxel,
            plot_kwargs=plot_kwargs, field_kwargs=field_kwargs)
        print(f'dictionary estimation: {_Progress._fmt(_time.time() - _t_init)}', flush=True)
        _dist, _FIELD_FIT_DIAG = _FIELD_FIT_DIAG, None
        if _dist_on:
            if _dist:
                _fig = plot_smooth_field_distribution(
                    _dist, savepath=dist_png, show=bool(show_distribution),
                    title='B1 smooth field fit: '
                          + ', '.join(f'{k}={v:g}' if isinstance(v, (int, float)) else f'{k}={v}'
                                      for k, v in _dist['settings'].items()))
                if not show_distribution:
                    plt.close(_fig)                     # saved only, not displayed
            elif show_distribution:
                print('note: show_distribution: no polynomial fit to show')

        positive_r20 = nonzeromask & (R20_hat > 0)
        safe_r20 = tc.where(positive_r20, R20_hat, tc.ones_like(R20_hat))
        T20_hat = tc.where(positive_r20, 1. / safe_r20, tc.full_like(R20_hat, 3000.0))

        save_map_nifti(PD0_hat, T_r2w, reconpath_PD0, override=True)
        save_map_nifti(R20_hat, T_r2w, reconpath_R20, override=True)
        save_map_nifti(T20_hat, T_r2w, reconpath_T20, override=True)
        save_map_nifti(nonzeromask.to(dtype=tc.float32), T_r2w, reconpath_mask, override=True)
        if estimateB1:
            save_map_nifti(B1_hat, T_r2w, reconpath_B1, override=True)

    else:
        PD0_hat = tc.tensor(read_nifti(reconpath_PD0, export_all=False), device=device, dtype=dtype)
        R20_hat = tc.tensor(read_nifti(reconpath_R20, export_all=False), device=device, dtype=dtype)
        T20_hat = tc.tensor(read_nifti(reconpath_T20, export_all=False), device=device, dtype=dtype)
        nonzeromask = tc.tensor(read_nifti(reconpath_mask, export_all=False), device=device, dtype=tc.bool)

        if estimateB1:
            B1_hat = tc.tensor(read_nifti(reconpath_B1, export_all=False), device=device, dtype=dtype)
            B1_idx_hat = b1_to_index(B1_hat, B1_values).ravel()
        else:
            B1_hat = None
            B1_idx_hat = None

    return PD0_hat, R20_hat, T20_hat, B1_hat, B1_idx_hat, nonzeromask, adj_tilde_r

def head_mask_from_template(template):
    """Single-blob head mask (brain + skull + scalp) from the template returned by load_lr_dataset.

    template : array/tensor, 3D or 4D (4D: the smallest axis is the echo axis; the first echo is used,
               as it has the most scalp signal). Gaussian smoothing, Otsu threshold, largest component,
               closing (bridges the dark skull and dropouts) and slice-wise hole filling of axial slices.
    Returns a bool numpy array with the spatial shape of the template."""
    FWHM_VOX = 3.     # Gaussian smoothing before thresholding (voxels)
    CLOSE_ITER = 3    # dilations/erosions of the closing
    FILL_AXIS = 2     # holes are filled slice by slice perpendicular to this axis (axial slices)

    a = template.detach().cpu().numpy() if hasattr(template, 'detach') else np.asarray(template)
    a = a.astype(np.float32)
    if a.ndim == 4:
        a = np.take(a, 0, axis=int(np.argmin(a.shape)))
    img = ndi.gaussian_filter(np.nan_to_num(a), FWHM_VOX / 2.355)
    thr = threshold_otsu(img)
    m = img > thr
    st = ndi.generate_binary_structure(3, 1)

    def largest(x):
        lab, n = ndi.label(x, structure=st)
        return x if n <= 1 else lab == (np.bincount(lab.ravel())[1:].argmax() + 1)

    m = largest(m)
    m = ndi.binary_dilation(m, st, iterations=CLOSE_ITER)
    # slice-wise: sinuses / ear canals / FOV edge stay closed
    m = np.moveaxis(m, FILL_AXIS, 0).copy()
    for k in range(m.shape[0]):
        m[k] = ndi.binary_fill_holes(m[k])
    m = np.moveaxis(m, 0, FILL_AXIS)
    m = ndi.binary_fill_holes(m)
    # erode back; border_value=1 keeps the mask from shrinking where the head touches the FOV edge
    m = ndi.binary_erosion(m, st, iterations=CLOSE_ITER, border_value=1)
    m = largest(m)
    print(f'head mask: threshold {thr:.4g}, {int(m.sum())} voxels ({100 * m.mean():.1f}% of the FOV)')
    return m



def welford_update(x, mean, M2, count):
    """One step of Welford's running mean and variance: count is the number of samples including x;
    the variance is M2 / count. mean and M2 are updated in place and returned."""
    delta = x - mean
    mean += delta / count
    M2 += delta * (x - mean)
    return mean, M2


def rician_chi2(tilde_s, s_hat, sigma):
    """Voxel-wise chi^2 = 2 [l - log(sqrt(2 pi) sigma)] (Eq. 21) of the measurements tilde_s given the predicted
    noiseless signal s_hat. l = -log p(tilde_s | s_hat, sigma) is the full Rician negative log-likelihood (Eq. 9):
    the data term of the cost function (rician_nll) plus the term -log(tilde_s / sigma^2), which does not depend
    on the parameters and is left out of the optimization. Computed in float64, because the two large terms of
    rician_nll (about SNR^2 / 2) nearly cancel."""
    ts = tilde_s.double().clamp_min(1e-12)
    sig = float(sigma)
    l = rician_nll(s_hat.double().clamp_min(0), ts, sig, scaling=False, reduction='none') - tc.log(ts / sig ** 2)
    return (2 * (l - np.log(np.sqrt(2 * np.pi) * sig))).float()


def project_mask(mask_hr, opx, num_angles, num_echoes, device, threshold=0.5):
    """LR masks Omega_m (num_angles, *lr): HR mask projected with A_m (operator of all echoes) and binarized."""
    if tc.is_tensor(mask_hr):
        mask_hr = mask_hr.detach().cpu().numpy()
    m = tc.as_tensor(np.asarray(mask_hr, dtype=np.float32), device=device)
    m = m.reshape(1, 1, *m.shape).repeat(num_angles, num_echoes, 1, 1, 1)
    return opx(m)[:, 0] > threshold


def goodness_of_fit(tilde_s, s_hat, sigma, lr_masks, discard_first_TE=False):
    """Goodness of fit of one dataset (Section 2.2.1, Eqs. 21-24), in the LR domain.

    tilde_s, s_hat : measured and predicted LR images (numAngles, numEchoes, *lr), all echoes
    lr_masks       : {tissue: LR masks Omega_m (numAngles, *lr)}
    discard_first_TE : the method did not fit echo 1 (then N = echoes 2..numEchoes)
    Returns
      chi2_map            : chi^2_{m,l}, mean over the fitted echoes of chi^2_{m,n,l} (Eq. 22), (numAngles, *lr)
      chi2_tissue_median  : {tissue: median of chi2_map within Omega_m, finite voxels, (numAngles,)} (Eq. 23)
      chi2_per_echo       : {tissue: mean of chi^2_{m,n,l} over the voxels of Omega_m of all images, for every
                             echo, (numEchoes,)} (Eq. 24)"""
    with tc.no_grad():
        q = rician_chi2(tilde_s, s_hat, sigma)                          # chi^2_{m,n,l}
        chi2 = q[:, 1:].mean(dim=1) if discard_first_TE else q.mean(dim=1)
        tissue_median = {t: tc.stack([chi2[a][m[a] & tc.isfinite(chi2[a])].median() for a in range(chi2.shape[0])]).cpu()
                         for t, m in lr_masks.items()}
        per_echo = {t: tc.stack([q[:, n][m].mean() for n in range(q.shape[1])]).cpu() for t, m in lr_masks.items()}
    return {'chi2_map': chi2.cpu(), 'chi2_tissue_median': tissue_median, 'chi2_per_echo': per_echo}


# ====================================================================================================
# 9. Result loading and figures
# ====================================================================================================

# methods of the article: folder names, names in the text tables, titles in the figures (article notation)
METHODS = ('t2srr', 't2srr_no_te1', 't2spring')
METHOD_NAMES = {'t2srr': 'T2-SRR', 't2srr_no_te1': 'T2-SRR without first echo', 't2spring': 'T2-SPRING'}
METHOD_TITLES = {'t2srr': 'T2-SRR', 't2srr_no_te1': r'T2-SRR$_{\setminus TE_1}$', 't2spring': 'T2-SPRING'}
METHOD_COLORS = {'t2srr': '#4CA3E8', 't2srr_no_te1': '#FF9A3C', 't2spring': '#4CD04C'}
VIEW_LABELS = ('Axial', 'Coronal', 'Sagittal')
FACECOLOR = '#262626'                     # background of the figures


def fmt_quartiles(values, decimals=2):
    """'median [Q1, Q3]' of the finite values ('n/a' if there are none)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not v.size:
        return 'n/a'
    q1, md, q3 = np.percentile(v, [25, 50, 75])
    return f'{md:.{decimals}f} [{q1:.{decimals}f}, {q3:.{decimals}f}]'


def plot_ortho_groups(groups, title, offset=(0, 0, 0), t2_clim=(40.0, 140.0), t2_cmap=None,
                      t2_cbar_label=r'$T_2$ [ms]', b1_clim=(0.7, 1.2), b1_cmap='viridis',
                      b1_cbar_label=r'$B_1^+$ [a.u.]', view_labels=VIEW_LABELS, flip_axis1=False, col_width_in=2.4,
                      col_spacing_in=0.10, group_spacing_in=0.30, row_spacing_in=0.12,
                      facecolor=FACECOLOR, title_fontsize=16, group_title_fontsize=12,
                      col_title_fontsize=12, view_fontsize=12, cbar_fontsize=12,
                      save_path=None, save_mode=True, save_dpi=300, wm_mask=None, gm_mask=None):
    """Orthogonal views (rows: axial, coronal, sagittal) of groups of columns, with one color bar per kind of map.

    groups : list of (group_title, columns); columns = list of (column_title, volume, mask, kind),
             kind = 't2' or 'b1'. Group titles in bold; T2 colorbar first, then B1, on the right.
    Slices selected with crop_nan_volume and get_slices(offset); flip_axis1 reverses axis 1 of every volume and
    mask. Groups whose title is wider than their columns get extra space on both sides, so that the titles do
    not overlap.

    wm_mask, gm_mask : optional tissue masks (same shape as the volumes). When given, the median [Q1, Q3]
             of every column within each tissue mask is printed and, if save_path is set, written to
             <save_path without extension>.txt next to the figure. T2 columns in ms, B1 columns in a.u.
             (B1 columns also report the 1st-99th percentile range within the column's own mask)."""
    # tissue statistics (median [Q1, Q3]) of every column
    tissues = [(n, np.asarray(m, dtype=bool)) for n, m in (('WM', wm_mask), ('GM', gm_mask)) if m is not None]
    if tissues:
        _setminus = lambda s: s.replace(METHOD_TITLES['t2srr_no_te1'], METHOD_NAMES['t2srr_no_te1'])
        _plain = lambda s: re.sub(r'\\(widehat|mathbfit|mathbf|mathit|mathrm)', '', s).replace('$', '') \
                           .replace('{', '').replace('}', '').replace('\\', '').strip()
        plain = lambda s: _plain(_setminus(s))
        lines = [f'Tissue median [Q1, Q3] - {plain(title)}',
                 f'{"Group":<28s} {"Map":<10s} {"Unit":<5s} '
                 + '  '.join(f'{n + " median [Q1, Q3]":>26s}' for n, _ in tissues) + f'  {"p1 - p99 (column mask)":>24s}']
        lines.append('-' * len(lines[1]))
        for group_title, columns in groups:
            for col_title, vol, msk, kind in columns:
                vol = np.asarray(vol, dtype=float)
                cells = [fmt_quartiles(vol[tm], 2 if kind == 't2' else 3) for _, tm in tissues]
                rng = ''
                if kind == 'b1':
                    v = vol[np.asarray(msk, dtype=bool) & np.isfinite(vol)]
                    if v.size:
                        p1, p99 = np.percentile(v, [1, 99])
                        rng = f'{p1:.3f} - {p99:.3f}'
                lines.append(f'{plain(group_title):<28s} {plain(col_title):<10s} {("ms" if kind == "t2" else "a.u."):<5s} '
                             + '  '.join(f'{c:>26s}' for c in cells) + f'  {rng:>24s}')
        table_text = '\n'.join(lines)
        print('\n' + table_text + '\n')
        if save_path is not None and save_mode:
            table_path = os.path.splitext(save_path)[0] + '.txt'
            with open(table_path, 'w', encoding='utf-8') as fh:
                fh.write(table_text + '\n')
            print(f'Saved tissue table to {table_path}')

    fg = 'white' if np.mean(to_rgb(facecolor)) < 0.5 else 'black'
    cmaps = {'t2': t2_cmap if t2_cmap is not None else 'viridis', 'b1': b1_cmap}
    clims = {'t2': t2_clim, 'b1': b1_clim}
    labels = {'t2': t2_cbar_label, 'b1': b1_cbar_label}

    cols = []                                       # (group index, column title, slices, kind)
    for g, (_, columns) in enumerate(groups):
        for col_title, vol, msk, kind in columns:
            vol = np.asarray(vol, dtype=float)
            msk = np.asarray(msk, dtype=bool)
            if flip_axis1:
                vol, msk = vol[:, ::-1], msk[:, ::-1]
            cropped = crop_nan_volume(np.where(msk, vol, np.nan))
            cols.append((g, col_title, get_slices(cropped, offset), kind))
    kinds = [k for k in ('t2', 'b1') if any(c[3] == k for c in cols)]

    # extra space around groups whose (bold) title is wider than the group
    pad = []
    for g, (group_title, columns) in enumerate(groups):
        w_group = len(columns) * col_width_in + (len(columns) - 1) * col_spacing_in
        w_title = len(group_title) * 0.62 * group_title_fontsize / 72 + 0.1
        pad.append(max(0.0, w_title - w_group) / 2)

    n_rows = 3
    row_ratio = [max(c[2][r].shape[0] / c[2][r].shape[1] for c in cols) for r in range(n_rows)]
    row_h = [col_width_in * rr for rr in row_ratio]
    left_in, top_in, bottom_in = 0.45, 0.45 + 0.35 + 0.35, 0.15
    cbar_gap, cbar_w, cbar_lab, cbar_sep = 0.20, 0.16, 0.75, 0.25
    x_pos, x = [], left_in + pad[0]
    for i, c in enumerate(cols):
        if i > 0:
            g_prev = cols[i - 1][0]
            x += (group_spacing_in + pad[g_prev] + pad[c[0]]) if c[0] != g_prev else col_spacing_in
        x_pos.append(x)
        x += col_width_in
    x += pad[cols[-1][0]]
    grid_w = x - left_in
    grid_h = sum(row_h) + (n_rows - 1) * row_spacing_in
    right_in = len(kinds) * (cbar_gap + cbar_w + cbar_lab) + (len(kinds) - 1) * cbar_sep
    fig_w, fig_h = left_in + grid_w + right_in, top_in + grid_h + bottom_in
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=facecolor)

    def rect(x_in, y_top_in, w_in, h_in):
        return [x_in / fig_w, 1 - (y_top_in + h_in) / fig_h, w_in / fig_w, h_in / fig_h]

    ims = {}
    y, row_tops = top_in, []
    for r in range(n_rows):
        row_tops.append(y)
        for (g, col_title, slices, kind), xc in zip(cols, x_pos):
            ax = fig.add_axes(rect(xc, y, col_width_in, row_h[r]))
            ax.set_facecolor(facecolor)
            ax.axis('off')
            ims[kind] = ax.imshow(slices[r], cmap=cmaps[kind], vmin=clims[kind][0], vmax=clims[kind][1])
            ax.set_anchor('N')
            if r == 0:
                ax.set_title(col_title, fontsize=col_title_fontsize, pad=6, color=fg)
        y += row_h[r] + row_spacing_in

    fig.suptitle(title, fontsize=title_fontsize, color=fg, x=(left_in + grid_w / 2) / fig_w,
                 y=1 - 0.12 / fig_h, va='top')
    for g, (group_title, _) in enumerate(groups):
        xs = [xc for (gg, *_), xc in zip(cols, x_pos) if gg == g]
        gx = (xs[0] + xs[-1] + col_width_in) / 2
        fig.text(gx / fig_w, 1 - 0.55 / fig_h, group_title, ha='center', va='top',
                 fontsize=group_title_fontsize, fontweight='bold', color=fg)
    for r, view in enumerate(view_labels):
        fig.text(0.12 / fig_w, 1 - (row_tops[r] + row_h[r] / 2) / fig_h, view, va='center', ha='left',
                 rotation=90, fontsize=view_fontsize, color=fg)

    xc = left_in + grid_w
    for i, kind in enumerate(kinds):
        xc += cbar_gap if i == 0 else cbar_lab + cbar_sep + cbar_gap
        cax = fig.add_axes(rect(xc, top_in, cbar_w, grid_h))
        cb = fig.colorbar(ims[kind], cax=cax)
        cb.outline.set_edgecolor(fg)
        cb.ax.yaxis.set_tick_params(color=fg, labelsize=cbar_fontsize)
        plt.setp(cb.ax.get_yticklabels(), color=fg)
        cb.set_label(labels[kind], color=fg, fontsize=cbar_fontsize, labelpad=10, rotation=90)
        xc += cbar_w

    if save_path is not None and save_mode:
        fig.savefig(save_path, dpi=save_dpi, bbox_inches='tight', pad_inches=0.05,
                    facecolor=fig.get_facecolor())
        plt.close(fig)
    else:
        plt.show()


def plot_ortho_maps(columns, title, offset=(0, 0, 0), clim=(0.8, 2.5), cmap='magma',
                   cbar_label=r'$\chi^2$', view_labels=VIEW_LABELS, flip_axis1=False, col_width_in=2.4,
                   col_spacing_in=0.10, row_spacing_in=0.12,
                   facecolor=FACECOLOR, title_fontsize=14, col_title_fontsize=12, view_fontsize=12,
                   cbar_fontsize=12, save_path=None, save_dpi=300):
    """columns: list of (column_title, volume on the HR grid, mask). Rows: axial, coronal, sagittal; slices as
    in plot_ortho_groups (crop_nan_volume and get_slices(offset), flip_axis1); one color bar on the right."""
    fg = 'white' if np.mean(to_rgb(facecolor)) < 0.5 else 'black'
    cols = []
    for col_title, vol, msk in columns:
        vol, msk = np.asarray(vol, dtype=float), np.asarray(msk, dtype=bool)
        if flip_axis1:
            vol, msk = vol[:, ::-1], msk[:, ::-1]
        cropped = crop_nan_volume(np.where(msk, vol, np.nan))
        cols.append((col_title, get_slices(cropped, offset)))
    n_rows = 3
    row_h = [col_width_in * max(c[1][r].shape[0] / c[1][r].shape[1] for c in cols) for r in range(n_rows)]
    left_in, top_in, bottom_in = 0.45, 0.45 + 0.35, 0.15
    cbar_gap, cbar_w, cbar_lab = 0.20, 0.16, 0.75
    grid_w = len(cols) * col_width_in + (len(cols) - 1) * col_spacing_in
    grid_h = sum(row_h) + (n_rows - 1) * row_spacing_in
    fig_w, fig_h = left_in + grid_w + cbar_gap + cbar_w + cbar_lab, top_in + grid_h + bottom_in
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=facecolor)
    rect = lambda x, y, w, h: [x / fig_w, 1 - (y + h) / fig_h, w / fig_w, h / fig_h]
    y, row_tops = top_in, []
    for r in range(n_rows):
        row_tops.append(y)
        for c, (col_title, slices) in enumerate(cols):
            ax = fig.add_axes(rect(left_in + c * (col_width_in + col_spacing_in), y, col_width_in, row_h[r]))
            ax.set_facecolor(facecolor)
            ax.axis('off')
            im = ax.imshow(slices[r], cmap=cmap, vmin=clim[0], vmax=clim[1])
            ax.set_anchor('N')
            if r == 0:
                ax.set_title(col_title, fontsize=col_title_fontsize, pad=6, color=fg)
        y += row_h[r] + row_spacing_in
    fig.suptitle(title, fontsize=title_fontsize, color=fg, x=(left_in + grid_w / 2) / fig_w,
                 y=1 - 0.12 / fig_h, va='top')
    for r, view in enumerate(view_labels):
        fig.text(0.12 / fig_w, 1 - (row_tops[r] + row_h[r] / 2) / fig_h, view, va='center', ha='left',
                 rotation=90, fontsize=view_fontsize, color=fg)
    cax = fig.add_axes(rect(left_in + grid_w + cbar_gap, top_in, cbar_w, grid_h))
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_edgecolor(fg)
    cb.ax.yaxis.set_tick_params(color=fg, labelsize=cbar_fontsize)
    plt.setp(cb.ax.get_yticklabels(), color=fg)
    cb.set_label(cbar_label, color=fg, fontsize=cbar_fontsize, labelpad=10, rotation=90)
    if save_path is not None:
        fig.savefig(save_path, dpi=save_dpi, bbox_inches='tight', pad_inches=0.05, facecolor=fig.get_facecolor())
        plt.close(fig)
    else:
        plt.show()


def plot_chi2_per_echo(profiles, title, save_path=None, save_dpi=300):
    """Goodness of fit per echo chi^2_n (Eq. 24), one panel per tissue (rows), log scale; 1 = noise level.

    profiles : {tissue: {modality: chi^2_n of the echoes (NaN for the echoes that were not fitted)}}"""
    fg = 'white'
    fig, axs = plt.subplots(len(profiles), 1, figsize=(4.2, 2.3 * len(profiles) + 1.0), facecolor=FACECOLOR)
    for ax, (tissue, curves) in zip(np.atleast_1d(axs), profiles.items()):
        ax.set_facecolor(FACECOLOR)
        ax.axhline(1, color=fg, lw=0.8, zorder=1)
        for modality, prof in curves.items():
            n = np.arange(1, prof.size + 1)
            ax.plot(n, np.clip(prof, 1e-2, None), '-o', color=METHOD_COLORS[modality], lw=1.2, ms=3, mew=0,
                    label=METHOD_TITLES[modality], zorder=2)
        ax.set_yscale('log')
        ax.set_xlim(0.25, n[-1] + 0.75)
        ax.set_ylim(0.8, 70)
        ax.set_xticks(range(2, n[-1] + 1, 2))
        ax.set_yticks([1, 2, 5, 10, 20, 50])
        ax.set_yticklabels(['1', '2', '5', '10', '20', '50'])
        ax.minorticks_off()
        ax.tick_params(colors=fg, labelsize=9)
        for sp in ax.spines.values():
            sp.set_color(fg)
        ax.set_title(tissue, color=fg, fontsize=10)
        ax.set_ylabel(r'$\chi^2_n$', color=fg)
    ax.set_xlabel('Echo index $n$', color=fg)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.35), frameon=False, labelcolor=fg, fontsize=9)
    fig.suptitle(title, color=fg, fontsize=11)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=save_dpi, bbox_inches='tight', pad_inches=0.05, facecolor=FACECOLOR)
        plt.close(fig)
    else:
        plt.show()


def plot_test_retest(
        test_param, retest_param, sd_param, param_idx, title, mask, *,
        modality_titles=None, experiment_titles=('Test', 'Retest', 'rSD'),
        clim=None, cmap=None, sd_clim=None, sd_cmap='magma',
        cbar_label='T2 [ms]', sd_cbar_label='rSD [%]', offset=(0, 0, 0),
        save_path=None, save_mode=True, save_dpi=300,
        col_width_in=2.0, col_spacing_in=0.10, row_spacing_in=0.10,
        modalities_titles_fontsize=10, labels_fontsize=9,
        labeltext_fontsize=10, facecolor='#262626',
        visualization_mask=None, white_matter_mask=None, gray_matter_mask=None,
        min_value=None, max_value=None):
    """Plot Test, Retest, and rSD side-by-side under each reconstruction method.

    Input volumes use the same (methods, parameters, x, y, z) convention and
    the same ``crop_nan_volume`` / ``get_slices`` pipeline as
    :func:`plot_comparison_tight`.

    When ``white_matter_mask`` and/or ``gray_matter_mask`` are given, the
    median of every map (T2 for Test and Retest, rSD for the third column)
    is computed within each tissue mask, printed as a table (not part of the
    figure) and returned. ``min_value`` / ``max_value`` exclude values outside
    that open interval from the T2 medians, as in :func:`plot_comparison_tight`;
    they are not applied to rSD.

    Returns
    -------
    dict
        ``{method_title: {experiment_title: {'WM': median, 'GM': median}}}``,
        containing only the tissues whose mask was supplied (empty dicts
        when no tissue mask is given).
    """
    test_param = np.asarray(test_param)
    retest_param = np.asarray(retest_param)
    sd_param = np.asarray(sd_param)
    mask = np.asarray(mask, dtype=bool)

    if test_param.shape != retest_param.shape:
        raise ValueError('test_param and retest_param must have the same shape.')
    if test_param.ndim != 5:
        raise ValueError('test_param and retest_param must have shape (methods, parameters, x, y, z).')
    n_methods = test_param.shape[0]
    if modality_titles is None:
        modality_titles = ['T2-SRR', 'T2-SRR without first echo', 'T2-SPRING']
    if len(modality_titles) != n_methods:
        raise ValueError('modality_titles must match the number of methods.')
    if len(experiment_titles) != 3:
        raise ValueError("experiment_titles must contain ('Test', 'Retest', 'rSD').")

    if sd_param.ndim == 4:
        sd_param = sd_param[:, np.newaxis, ...]
    if sd_param.ndim != 5 or sd_param.shape[0] != n_methods:
        raise ValueError('sd_param must have shape (methods, parameters, x, y, z).')
    if sd_param.shape[1] <= param_idx:
        raise ValueError('param_idx is outside the rSD parameter axis.')
    if sd_param.shape[2:] != test_param.shape[2:]:
        raise ValueError('rSD maps must have the same spatial shape as the test/retest maps.')
    if mask.shape != test_param.shape[2:]:
        raise ValueError('mask must have the same spatial shape as the maps.')

    vis_mask = mask if visualization_mask is None else np.asarray(visualization_mask, dtype=bool)
    if vis_mask.shape != mask.shape:
        raise ValueError('visualization_mask must have the same spatial shape as the maps.')

    # ---------------------------------------------------------
    # Median values within the tissue masks
    # ---------------------------------------------------------
    tissue_masks = []
    for tissue_name, tissue_mask in (('WM', white_matter_mask), ('GM', gray_matter_mask)):
        if tissue_mask is None:
            continue
        tissue_mask = np.asarray(tissue_mask, dtype=bool)
        if tissue_mask.shape != mask.shape:
            raise ValueError(
                f'{tissue_name} mask must have the same spatial shape as the maps.'
            )
        tissue_masks.append((tissue_name, tissue_mask))

    def tissue_median(volume, tissue_mask, apply_range):
        vals = np.asarray(volume)[tissue_mask]
        vals = vals[np.isfinite(vals)]
        if apply_range:
            if min_value is not None:
                vals = vals[vals > min_value]
            if max_value is not None:
                vals = vals[vals < max_value]
        return float(np.median(vals)) if vals.size else np.nan

    tissue_medians = {}
    for method, method_name in enumerate(modality_titles):
        method_medians = {}
        for exp_label, volume, is_t2 in (
                (experiment_titles[0], test_param[method, param_idx], True),
                (experiment_titles[1], retest_param[method, param_idx], True),
                (experiment_titles[2], sd_param[method, param_idx], False)):
            method_medians[exp_label] = {
                tissue_name: tissue_median(volume, tissue_mask, apply_range=is_t2)
                for tissue_name, tissue_mask in tissue_masks
            }
        tissue_medians[method_name] = method_medians

    if tissue_masks:
        def unit_of(label, default):
            # e.g. r'$\mathbf{T2}$ [ms]' -> 'ms'
            if not label:
                return default
            plain = (label.replace(r'\mathbf{', '').replace('}', '').replace('$', ''))
            if '[' in plain and ']' in plain:
                return plain.split('[')[1].split(']')[0].strip()
            return default

        t2_unit = unit_of(cbar_label, '')
        sd_unit = unit_of(sd_cbar_label, '')
        headers = [
            f'{experiment_titles[0]}' + (f' [{t2_unit}]' if t2_unit else ''),
            f'{experiment_titles[1]}' + (f' [{t2_unit}]' if t2_unit else ''),
            f'{experiment_titles[2]}' + (f' [{sd_unit}]' if sd_unit else ''),
        ]
        method_w = max(len('Method'), *(len(name) for name in modality_titles))
        tissue_w = len('Tissue')
        value_w = max(10, *(len(h) for h in headers))
        header_line = (
            f'{"Method":<{method_w}}  {"Tissue":<{tissue_w}}  '
            + '  '.join(f'{h:>{value_w}}' for h in headers)
        )
        table_lines = [
            f'Median values within tissue masks - {title}',
            header_line,
            '-' * len(header_line),
        ]
        for method_name in modality_titles:
            for i, (tissue_name, _) in enumerate(tissue_masks):
                values = [
                    tissue_medians[method_name][col_label][tissue_name]
                    for col_label in experiment_titles
                ]
                table_lines.append(
                    f'{(method_name if i == 0 else ""):<{method_w}}  '
                    f'{tissue_name:<{tissue_w}}  '
                    + '  '.join(f'{v:>{value_w}.2f}' for v in values)
                )
        table_text = '\n'.join(table_lines)
        print(f'\n{table_text}\n')

        # Save the table next to the figure, same name with a .txt extension
        if save_path is not None and save_mode:
            table_path = os.path.splitext(save_path)[0] + '.txt'
            with open(table_path, 'w', encoding='utf-8') as table_file:
                table_file.write(table_text + '\n')
            print(f'Saved median table to {table_path}')

    def limits(data, use_mask, supplied, zero_min=False):
        if supplied is not None:
            return float(supplied[0]), float(supplied[1])
        vals = np.asarray(data)[..., use_mask]
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            return (0., 1.)
        lo = 0. if zero_min else float(np.nanmin(vals))
        hi = float(np.nanmax(vals))
        if not np.isfinite(hi) or hi <= lo:
            hi = lo + 1.
        return lo, hi

    vmin, vmax = limits(test_param[:, param_idx], vis_mask, clim)
    sd_vmin, sd_vmax = limits(sd_param[:, param_idx], vis_mask, sd_clim, zero_min=True)
    if cmap is None:
        cmap = 'viridis'

    views = ('Axial', 'Coronal', 'Sagittal')
    # Columns are grouped as [Test, Retest, rSD] for each method.
    columns = []
    for method in range(n_methods):
        for volume, kind in (
                (test_param[method, param_idx], 't2'),
                (retest_param[method, param_idx], 't2'),
                (sd_param[method, param_idx], 'sd')):
            visible = np.where(vis_mask, volume, np.nan)
            cropped = crop_nan_volume(visible)
            columns.append((get_slices(cropped, offset), kind))

    row_ratios = [
        max(slices[row].shape[0] / slices[row].shape[1] for slices, _ in columns)
        for row in range(3)
    ]
    row_heights = [col_width_in * ratio for ratio in row_ratios]
    n_cols = len(columns)
    left_in = 0.45
    cbar_gap, cbar_w, cbar_between, cbar_label_w = 0.18, 0.14, 1.00, 0.72
    right_in = cbar_gap + cbar_w + cbar_between + cbar_w + cbar_label_w
    title_h, method_h, label_h = 0.34, 0.34, 0.28
    top_in = title_h + method_h + label_h
    bottom_pad = 0.16
    grid_w = n_cols * col_width_in + (n_cols - 1) * col_spacing_in
    grid_h = sum(row_heights) + 2 * row_spacing_in
    fig_w = left_in + grid_w + right_in
    fig_h = top_in + grid_h + bottom_pad
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=facecolor)
    fg = 'white' if np.mean(to_rgb(facecolor)) < 0.5 else 'black'

    def rect(x_in, y_top_in, w_in, h_in):
        return [x_in / fig_w, 1 - (y_top_in + h_in) / fig_h, w_in / fig_w, h_in / fig_h]

    # The title is anchored to the center of the middle method, not the whole figure.
    middle_method = min(1, n_methods - 1)
    middle_center_in = left_in + (middle_method * 3 + 1.5) * (col_width_in + col_spacing_in) - col_spacing_in / 2
    fig.text(middle_center_in / fig_w, 1 - title_h / (2 * fig_h), title,
             ha='center', va='center', fontsize=15, color=fg)

    for method, name in enumerate(modality_titles):
        first_col = method * 3
        x_left = left_in + first_col * (col_width_in + col_spacing_in)
        x_right = x_left + 3 * col_width_in + 2 * col_spacing_in
        fig.text(((x_left + x_right) / 2) / fig_w,
                 1 - (title_h + method_h / 2) / fig_h,
                 name.replace('_', ' '), ha='center', va='center',
                 fontsize=modalities_titles_fontsize, fontweight='bold', color=fg)
        for j, col_label in enumerate(experiment_titles):
            x = left_in + (first_col + j) * (col_width_in + col_spacing_in)
            fig.text((x + col_width_in / 2) / fig_w,
                     1 - (title_h + method_h + label_h / 2) / fig_h,
                     col_label, ha='center', va='center', fontsize=labels_fontsize, color=fg)

    # Draw maps without transposing or swapping any spatial axes.
    images = {'t2': None, 'sd': None}
    y_top = top_in
    for row in range(3):
        row_h = row_heights[row]
        for col, (slices, kind) in enumerate(columns):
            x = left_in + col * (col_width_in + col_spacing_in)
            ax = fig.add_axes(rect(x, y_top, col_width_in, row_h))
            ax.set_facecolor(facecolor)
            if kind == 't2':
                im = ax.imshow(slices[row], cmap=cmap, vmin=vmin, vmax=vmax)
            else:
                im = ax.imshow(slices[row], cmap=sd_cmap, vmin=sd_vmin, vmax=sd_vmax)
            images[kind] = im
            ax.axis('off')
            ax.set_anchor('N')
        fig.text(0.10 / fig_w, 1 - (y_top + row_h / 2) / fig_h,
                 views[row], va='center', ha='left', rotation=90,
                 fontsize=11, color=fg)
        y_top += row_h + row_spacing_in

    # Two independent colorbars on the right, both spanning the map rows.
    cb_x = left_in + grid_w + cbar_gap
    cax_t2 = fig.add_axes(rect(cb_x, top_in, cbar_w, grid_h))
    cb1 = fig.colorbar(images['t2'], cax=cax_t2)
    cb1.outline.set_edgecolor(fg)
    cb1.ax.tick_params(color=fg, labelsize=labels_fontsize)
    plt.setp(cb1.ax.get_yticklabels(), color=fg)
    if cbar_label:
        cb1.set_label(cbar_label, color=fg, fontsize=labeltext_fontsize, labelpad=7)

    cax_sd = fig.add_axes(rect(cb_x + cbar_w + cbar_between, top_in, cbar_w, grid_h))
    cb2 = fig.colorbar(images['sd'], cax=cax_sd)
    cb2.outline.set_edgecolor(fg)
    cb2.ax.tick_params(color=fg, labelsize=labels_fontsize)
    plt.setp(cb2.ax.get_yticklabels(), color=fg)
    if sd_cbar_label:
        cb2.set_label(sd_cbar_label, color=fg, fontsize=labeltext_fontsize, labelpad=7)

    if save_path is not None and save_mode:
        fig.savefig(save_path, dpi=save_dpi, bbox_inches='tight',
                    pad_inches=0.05, facecolor=fig.get_facecolor())
        plt.close(fig)
    else:
        plt.show()

    return tissue_medians

def plot_monte_carlo_metrics(std, bias, rmse, param_idx, title, mask, clim=None, cmap='magma',
                     save_mode=True, show_mean=False, offset=(0, 0, 0), save_path=None,
                     save_dpi=300, scaling=None, cbar_label=None, visualization_mask=None,
                     col_spacing_in=0.25, fig_w_extra_space=2.8, fig_w_add=0.0,
                     min_value=None, max_value=None, clim_by_metric=None,
                     white_matter_mask=None, gray_matter_mask=None,
                     colorbar_width_fraction=0.72, mask_metric='mean',
                     symmetric_bias_colormap=False, save_as_table=False,
                     modality_titles=None):

    """Plot STD, signed bias, and RMSE grouped by metric.

    `modality_titles` overrides the method names (default: T2-SRR, T2-SRR without
    first echo, T2-SPRING), e.g. ['T2-SPRING'] when only one method is plotted.

    `save_as_table=True` leaves the tissue values out of the figure. They are
    printed as a table instead and, when the figure is saved, written to a
    .txt file with the same path and name as the image (e.g. fig.png ->
    fig.txt). The table contains the WM/GM mean (or median and IQR, with
    mask_metric='median') of every metric and method, whether or not
    show_mean is set; it needs at least one tissue mask.
    """

    from matplotlib.colors import ListedColormap

    if mask_metric not in ('mean', 'median'):
        raise ValueError("mask_metric must be 'mean' or 'median'.")

    facecolor = '#262626'

    metric_arrays = [
        np.asarray(std)[:, param_idx],
        np.asarray(bias)[:, param_idx],
        np.asarray(rmse)[:, param_idx],
    ]

    metric_titles = ['rSD', 'rBIAS', 'rRMSE']

    num_modalities = metric_arrays[0].shape[0]
    num_metrics = len(metric_arrays)
    num_columns = num_modalities * num_metrics

    # ---------------------------------------------------------
    # Scaling
    # ---------------------------------------------------------
    if scaling is not None:
        scale_array = np.asarray(scaling, dtype=np.float64)
        scale_array = np.squeeze(scale_array)

        safe_scaling = np.where(
            np.abs(scale_array) > 0,
            scale_array,
            np.nan
        )

        for metric_idx, metric_array in enumerate(metric_arrays):
            metric_arrays[metric_idx] = np.divide(
                metric_array,
                safe_scaling,
                out=np.full_like(metric_array, np.nan, dtype=np.float64),
                where=np.isfinite(safe_scaling) & (np.abs(safe_scaling) > 0),
            )

    # ---------------------------------------------------------
    # Color limits
    # ---------------------------------------------------------
    if clim_by_metric is not None:

        if len(clim_by_metric) != num_metrics:
            raise ValueError(
                f'clim_by_metric must contain {num_metrics} (vmin, vmax) pairs.'
            )

        metric_clims = list(clim_by_metric)

    else:
        metric_clims = []

        for metric_idx, metric_array in enumerate(metric_arrays):

            if clim is None:
                valid_values = metric_array[np.isfinite(metric_array)]

                if valid_values.size == 0:
                    metric_vmin, metric_vmax = 0.0, 1.0

                else:
                    metric_vmin = np.min(valid_values)
                    metric_vmax = 2 * np.median(np.abs(valid_values))

                    if metric_idx == 1 and symmetric_bias_colormap:
                        limit = max(abs(metric_vmin), abs(metric_vmax))
                        metric_vmin, metric_vmax = -limit, limit

                    if (
                        not np.isfinite(metric_vmin)
                        or not np.isfinite(metric_vmax)
                        or metric_vmin == metric_vmax
                    ):
                        metric_vmin, metric_vmax = 0.0, 1.0

            else:
                metric_vmin, metric_vmax = clim

            if metric_idx == 1 and symmetric_bias_colormap:
                limit = max(abs(metric_vmin), abs(metric_vmax))
                if not np.isfinite(limit) or limit == 0:
                    limit = 1.0
                metric_vmin, metric_vmax = -limit, limit

            metric_clims.append((metric_vmin, metric_vmax))

    # ---------------------------------------------------------
    # Figure geometry
    # ---------------------------------------------------------
    fig_w = 2.0 * num_columns + fig_w_extra_space + fig_w_add
    fig_h = 8.4

    left = 0.08
    right = 0.96
    top = 0.90
    bottom = 0.06

    fig = plt.figure(
        figsize=(fig_w, fig_h),
        facecolor=facecolor
    )

    fig.subplots_adjust(
        left=left,
        right=right,
        top=top,
        bottom=bottom
    )

    # ---------------------------------------------------------
    # Horizontal spacing
    # ---------------------------------------------------------
    avail_w_in = fig_w * (right - left)

    total_spacing_in = (
        col_spacing_in * (num_columns - 1)
    )

    ax_w_in = (
        avail_w_in - total_spacing_in
    ) / num_columns

    if ax_w_in <= 0:
        raise ValueError(
            f"Figure too narrow: avail_w_in={avail_w_in:.2f} in, "
            f"spacing={total_spacing_in:.2f} in. "
            f"Increase fig_w_add or reduce col_spacing_in."
        )

    wspace = col_spacing_in / ax_w_in

    # ---------------------------------------------------------
    # Grid
    #
    # row 0: method names
    # row 1: axial
    # row 2: coronal
    # row 3: sagittal
    # row 4: tissue means (when enabled)
    # final row: colorbar
    # ---------------------------------------------------------
    # With save_as_table the tissue values go to the table, not below the maps
    show_text = show_mean and not save_as_table
    mean_row = 4 if show_text else None
    colorbar_row = 5 if show_text else 4

    height_ratios = [
        0.20,   # method names
        1.00,   # axial
        1.00,   # coronal
        1.00,   # sagittal
    ]

    if show_text:
        height_ratios.append(0.28)  # tissue means

    height_ratios.append(0.10)      # colorbar region

    gs = GridSpec(
        len(height_ratios),
        num_columns,
        figure=fig,
        wspace=wspace,
        hspace=0.08,
        height_ratios=height_ratios,
    )

    title_axes = np.empty(num_columns, dtype=object)
    img_axes = np.empty((3, num_columns), dtype=object)
    text_axes = np.empty(num_columns, dtype=object)

    # ---------------------------------------------------------
    # Method-title axes
    # ---------------------------------------------------------
    for col in range(num_columns):
        title_axes[col] = fig.add_subplot(gs[0, col])
        title_axes[col].axis('off')
        title_axes[col].set_facecolor(facecolor)

    # ---------------------------------------------------------
    # Image axes
    # ---------------------------------------------------------
    for row in range(3):
        for col in range(num_columns):
            img_axes[row, col] = fig.add_subplot(gs[row + 1, col])
            img_axes[row, col].set_facecolor(facecolor)

    # ---------------------------------------------------------
    # Tissue-mean axes
    # ---------------------------------------------------------
    if show_text:
        for col in range(num_columns):
            text_axes[col] = fig.add_subplot(gs[mean_row, col])
            text_axes[col].axis('off')
            text_axes[col].set_facecolor(facecolor)

    # ---------------------------------------------------------
    # Contour mask
    # ---------------------------------------------------------
    contour_slices = None

    if visualization_mask is not None:

        mask_for_vis = np.where(
            mask,
            visualization_mask.astype(float),
            np.nan
        )

        mask_for_vis = crop_nan_volume(
            mask_for_vis
        )

        contour_slices = get_slices(
            mask_for_vis,
            offset
        )

    # ---------------------------------------------------------
    # Labels
    # ---------------------------------------------------------
    modalities_titles = [
        'T2-SRR',
        'T2-SRR without first echo',
        'T2-SPRING'
    ]
    if modality_titles is not None:
        if len(modality_titles) != num_modalities:
            raise ValueError('modality_titles must match the number of methods.')
        modalities_titles = list(modality_titles)

    views = [
        'Axial',
        'Coronal',
        'Sagittal'
    ]

    metric_images = [None] * num_metrics

    # (modality_idx, tissue_name) -> {metric_title: (value, q1, q3)}
    table_stats = {}

    # ---------------------------------------------------------
    # Colormaps
    # ---------------------------------------------------------
    if symmetric_bias_colormap:
        # Mirror the colormap around zero so equal absolute values match.
        magma_colors = plt.get_cmap(cmap)(np.linspace(0.0, 1.0, 256))
        bias_colors = np.vstack((magma_colors[::-1], magma_colors[1:]))
        bias_cmap = ListedColormap(bias_colors, name=f'{cmap}_mirrored')
        metric_cmaps = [cmap, bias_cmap, cmap]
    else:
        metric_cmaps = [cmap, cmap, cmap]

    # ---------------------------------------------------------
    # Plot
    # ---------------------------------------------------------
    for metric_idx, metric_array in enumerate(metric_arrays):

        metric_vmin, metric_vmax = metric_clims[metric_idx]

        for modality_idx in range(num_modalities):

            col = (
                metric_idx * num_modalities
                + modality_idx
            )

            volume = metric_array[modality_idx]

            # -------------------------------------------------
            # Method name
            # -------------------------------------------------
            title_axes[col].text(
                0.5,
                0.35,
                modalities_titles[modality_idx],
                ha='center',
                va='center',
                fontsize=10,
                color='white'
            )

            # -------------------------------------------------
            # Visualization volume
            # -------------------------------------------------
            visualization_volume = np.where(
                (
                    mask
                    if visualization_mask is None
                    else visualization_mask
                ),
                volume,
                np.nan,
            )

            cropped_volume = crop_nan_volume(
                visualization_volume
            )

            slices = get_slices(
                cropped_volume,
                offset
            )

            # -------------------------------------------------
            # Tissue means
            # -------------------------------------------------
            tissue_means = []

            for tissue_name, tissue_mask in (
                ('WM', white_matter_mask),
                ('GM', gray_matter_mask),
            ):

                if tissue_mask is None:
                    continue

                tissue_volume = np.where(
                    tissue_mask,
                    volume,
                    np.nan
                )

                if min_value is not None:
                    tissue_volume = tissue_volume[
                        tissue_volume > min_value
                    ]

                if max_value is not None:
                    tissue_volume = tissue_volume[
                        tissue_volume < max_value
                    ]

                finite_tissue_values = tissue_volume[np.isfinite(tissue_volume)]

                if finite_tissue_values.size:
                    if mask_metric == 'median':
                        tissue_value = np.median(finite_tissue_values)
                        tissue_q1, tissue_q3 = np.percentile(
                            finite_tissue_values,
                            [25, 75],
                        )
                    else:
                        tissue_value = np.mean(finite_tissue_values)
                        tissue_q1 = tissue_q3 = np.nan
                else:
                    tissue_value = tissue_q1 = tissue_q3 = np.nan

                tissue_means.append(
                    (tissue_name, tissue_value, tissue_q1, tissue_q3)
                )
                table_stats.setdefault((modality_idx, tissue_name), {})[
                    metric_titles[metric_idx]
                ] = (tissue_value, tissue_q1, tissue_q3)

            # -------------------------------------------------
            # Anatomical views
            # -------------------------------------------------
            for row, image in enumerate(slices):

                ax = img_axes[row, col]

                metric_images[metric_idx] = ax.imshow(
                    image,
                    cmap=metric_cmaps[metric_idx],
                    vmin=metric_vmin,
                    vmax=metric_vmax
                )

                if contour_slices is not None:

                    contour_mask = contour_slices[row]

                    if np.any(~np.isnan(contour_mask)):
                        ax.contour(
                            contour_mask > 0.5,
                            levels=[0.5],
                            colors='white',
                            linewidths=0.5
                        )

                ax.axis('off')

            # -------------------------------------------------
            # Mean tissue values directly below sagittal map
            # -------------------------------------------------
            if show_text:

                if mask_metric == 'median':
                    lines = [
                        f'{name}: {value:.2f}; '
                        f'IQR: [{q1:.2f}, {q3:.2f}]%'
                        for name, value, q1, q3 in tissue_means
                    ]
                else:
                    lines = [
                        f'{name}: {value:.2f}%'
                        for name, value, _, _ in tissue_means
                    ]

                text_axes[col].text(
                    0.5,
                    0.82,
                    '\n'.join(lines),
                    ha='center',
                    va='top',
                    fontsize=9,
                    color='white',
                    linespacing=1.3
                )

    # ---------------------------------------------------------
    # Tissue statistics table (printed, and saved next to the figure)
    # ---------------------------------------------------------
    if save_as_table:
        tissue_names = [
            name for name, tissue_mask in (('WM', white_matter_mask),
                                           ('GM', gray_matter_mask))
            if tissue_mask is not None
        ]
        if not tissue_names:
            print('save_as_table=True, but no tissue mask was given; '
                  'no table written.')
        else:
            headers = []
            for metric_title in metric_titles:
                headers.append(f'{metric_title} {mask_metric} [%]')
                if mask_metric == 'median':
                    headers += [f'{metric_title} Q1 [%]', f'{metric_title} Q3 [%]']

            method_names = modalities_titles[:num_modalities]
            method_w = max(len('Method'), *(len(n) for n in method_names))
            tissue_w = len('Tissue')
            value_w = max(10, *(len(h) for h in headers))

            def fmt(value):
                if value is None or not np.isfinite(value):
                    return f'{"-":>{value_w}}'
                return f'{value:>{value_w}.2f}'

            header_line = (f'{"Method":<{method_w}}  {"Tissue":<{tissue_w}}  '
                           + '  '.join(f'{h:>{value_w}}' for h in headers))
            table_lines = [
                f'Tissue {mask_metric} values - {title}',
                header_line,
                '-' * len(header_line),
            ]
            for modality_idx, method_name in enumerate(method_names):
                for i, tissue_name in enumerate(tissue_names):
                    row_stats = table_stats.get((modality_idx, tissue_name), {})
                    values = []
                    for metric_title in metric_titles:
                        value, q1, q3 = row_stats.get(
                            metric_title, (np.nan, np.nan, np.nan))
                        values.append(value)
                        if mask_metric == 'median':
                            values += [q1, q3]
                    table_lines.append(
                        f'{(method_name if i == 0 else ""):<{method_w}}  '
                        f'{tissue_name:<{tissue_w}}  '
                        + '  '.join(fmt(v) for v in values)
                    )
            table_text = '\n'.join(table_lines)
            print(f'\n{table_text}\n')

            if save_path is not None and save_mode:
                table_path = os.path.splitext(save_path)[0] + '.txt'
                with open(table_path, 'w', encoding='utf-8') as table_file:
                    table_file.write(table_text + '\n')
                print(f'Saved tissue statistics table to {table_path}')

    # ---------------------------------------------------------
    # Metric group titles
    # ---------------------------------------------------------
    fig.canvas.draw()
    bias_group_center = None

    for metric_idx, metric_title in enumerate(metric_titles):

        first_col = metric_idx * num_modalities
        last_col = first_col + num_modalities - 1

        first_bbox = title_axes[first_col].get_position()
        last_bbox = title_axes[last_col].get_position()

        group_center = (
            first_bbox.x0
            + last_bbox.x1
        ) / 2

        if metric_idx == 1:  # rBIAS is the second metric group
            bias_group_center = group_center

        fig.text(
            group_center,
            first_bbox.y1 + 0.012,
            metric_title,
            ha='center',
            va='bottom',
            fontsize=11,
            fontweight='bold',
            color='white'
        )

    fig.suptitle(
        title,
        x=bias_group_center,
        fontsize=16,
        color='white'
    )

    # ---------------------------------------------------------
    # Shorter horizontal colorbars
    # ---------------------------------------------------------
    fig.canvas.draw()

    for metric_idx, metric_image in enumerate(metric_images):

        first_col = metric_idx * num_modalities
        last_col = first_col + num_modalities - 1

        # Full width occupied by this metric block
        first_bbox = img_axes[0, first_col].get_position()
        last_bbox = img_axes[0, last_col].get_position()

        group_x0 = first_bbox.x0
        group_x1 = last_bbox.x1
        group_width = group_x1 - group_x0

        # Shorter colorbar, centered within the block
        cbar_width = group_width * colorbar_width_fraction

        cbar_x0 = (
            group_x0
            + (group_width - cbar_width) / 2
        )

        # GridSpec row 5 determines vertical position/height
        temp_ax = fig.add_subplot(
            gs[colorbar_row, first_col:last_col + 1]
        )

        temp_bbox = temp_ax.get_position()
        temp_ax.remove()

        cax = fig.add_axes([
            cbar_x0,
            temp_bbox.y0,
            cbar_width,
            temp_bbox.height,
        ])

        cax.set_facecolor(facecolor)

        cbar = fig.colorbar(
            metric_image,
            cax=cax,
            orientation='horizontal'
        )

        cbar.ax.set_facecolor(facecolor)

        cbar.ax.xaxis.set_tick_params(
            color='white',
            labelsize=10,
            pad=1
        )

        plt.setp(
            cbar.ax.get_xticklabels(),
            color='white'
        )

        if cbar_label:

            if 'ERROR' in cbar_label:
                    col_label = cbar_label.replace(
                        'REL. ERROR',
                        metric_titles[metric_idx]
                    )
                    col_label = col_label.replace(
                        'ERROR',
                        metric_titles[metric_idx]
                    )
            else:
                col_label = cbar_label

            cbar.set_label(
                col_label,
                color='white',
                fontsize=9,
                labelpad=2
            )

    # ---------------------------------------------------------
    # Axial / Coronal / Sagittal labels
    # ---------------------------------------------------------
    fig.canvas.draw()

    for row, view in enumerate(views):

        row_bbox = img_axes[row, 0].get_position()

        fig.text(
            0.045,
            row_bbox.y0 + row_bbox.height / 2,
            view,
            va='center',
            ha='left',
            rotation=90,
            fontsize=12,
            color='white'
        )

    # ---------------------------------------------------------
    # Save / display
    # ---------------------------------------------------------
    if save_path is not None and save_mode:

        fig.savefig(
            save_path,
            dpi=save_dpi,
            bbox_inches='tight',
            facecolor=fig.get_facecolor()
        )

        plt.close(fig)

    else:
        plt.show()
