# T2-SPRING

[![DOI](https://zenodo.org/badge/github/1506139106.svg)](https://doi.org/10.5281/zenodo.25526097)

**T2** **S**lice-resolved extended **P**hase-graph super-**R**esolution reconstruction for **I**mproved
relaxometry mappi**NG** (Nicastro et al.).

T2-SPRING estimates isotropic high-resolution (HR) T2 maps from several anisotropic multi-slice multi-echo
spin-echo (MS-MESE) images acquired with different slice orientations. It combines a super-resolution
forward model (rigid motion, slice-profile blurring and through-plane downsampling) with the slice-resolved
extended phase graph (SEPG) signal model, so that stimulated echoes are modeled explicitly and the full echo
train is used. The B1+ map required by the SEPG model is estimated from the MS-MESE data themselves, with a
dictionary-based initialization that models B1+ as a smooth, center-bright field. Proton density and R2 maps
are then estimated by maximum a posteriori (MAP) estimation with a Rician likelihood and total variation
priors.

The repository contains the code used for the simulations and the in-vivo experiments of the article, and
can be used on other MS-MESE data.

## Citation

If you use this code, please cite (the same reference is in `CITATION.cff`, used by GitHub's "Cite this repository"):

> M. Nicastro, B. Jeurissen, J. Renders, C. Smekens, P. Fuchs, D. Iuso, Q. Beirinckx, D. H. J. Poot,
> J. Sijbers, A. J. den Dekker. *T2-SPRING: T2 Slice-resolved extended Phase-graph super-Resolution
> reconstruction for Improved relaxometry mappiNG.* (Reference to be completed upon publication.)

The image warping operators are provided by ImWIP; please also cite:

> J. Renders, B. Jeurissen, A.-T. Nguyen, J. De Beenhouwer, J. Sijbers. *ImWIP: Open-source image warping
> toolbox with adjoints and derivatives.* SoftwareX 24, 101524 (2023). https://doi.org/10.1016/j.softx.2023.101524

## Requirements

- Linux with an NVIDIA GPU and CUDA: the image warping (ImWIP, numba backend) runs on the GPU only. The
  optional C++/CUDA backend of ImWIP is not used, so the CUDA compiler `nvcc` is not needed.
- Python 3.10 or later.
- The Python packages in `requirements.txt` (the versions used for the article), including
  [ImWIP](https://github.com/RendersJens/ImWIP) 1.1.0, installed from GitHub.

## Installation

```bash
git clone https://github.com/<user>/T2-SPRING.git
cd T2-SPRING
conda create -n t2spring python=3.10 && conda activate t2spring
conda install -c conda-forge cuda-nvcc cuda-nvrtc "cuda-version=12.1"   # CUDA compiler libraries for the numba GPU kernels (numba 0.59 crashes with newer NVVM)
pip install numpy==1.26.2 cython==3.0.6          # needed to build ImWIP
pip install --no-build-isolation -r requirements.txt
conda env config vars set NUMBA_CUDA_USE_NVIDIA_BINDING=1 CUDA_HOME=$CONDA_PREFIX   # NVIDIA binding: numba 0.59 crashes with CUDA 13 drivers otherwise
conda deactivate && conda activate t2spring
```

The numba GPU kernels of ImWIP need the CUDA compiler libraries (NVVM, NVRTC) of a CUDA 12 toolkit, installed
above with conda; without conda, set `CUDA_HOME` to a system CUDA 12 installation instead. The NVIDIA driver
must support CUDA 12 or later (`nvidia-smi` shows the highest CUDA version it supports). Install the PyTorch
build that matches your CUDA version first if the default one does not (see https://pytorch.org).
All scripts are run from the repository root, e.g. `python run_simulations.py`.

## Repository structure

| File | Content |
|---|---|
| `utils.py` | All functions: paths, SEPG model, SLR slice profiles, super-resolution operators, dictionary-based initialization, MAP reconstruction, data I/O and figures. |
| `paths.json` | Folders and input files (see [Paths](#paths)). |
| `create_dictionary.py` | Precomputes the SEPG dictionaries and the echo-modulation matrices for the time-bandwidth products of the article (2, 4, 6, 8) or those given with `--tbw`. |
| `run_simulations.py` | Monte Carlo simulations: T2-SRR, T2-SRR without the first echo and T2-SPRING on simulated data. |
| `select_tau.py` | Selection of the regularization parameter tau_rho (maximum median SSIM of the T2 maps) from Monte Carlo runs on a grid of values. |
| `analyze_simulations.py` | Figures and tables of the simulations. |
| `select_tbw.py` | Selection of the time-bandwidth product TBW of the SLR pulses (lowest dictionary-fit residual in WM u GM, Table A1) on the in-vivo test data. |
| `normalize_image_range.py` | Intensity normalization of the in-vivo LR MS-MESE images by the WM first-echo signal of the reference image, and noise estimation (MP-PCA). |
| `run_motion_correction.py` | Joint rigid registration of the in-vivo LR MS-MESE images (mono-exponential model). |
| `run_in_vivo.py` | In-vivo reconstructions of the test and retest datasets. |
| `analyze_in_vivo.py` | Figures and tables of the in-vivo experiments. |

## Paths

All folders and input files used by the scripts are set in `paths.json`, in the repository root. Edit it to
point to your own folders before running any script. Paths can be absolute or start with `~`.

| Key | Required | Description |
|---|---|---|
| `brainweb_dir` | yes | Folder with the BrainWeb anatomical model of subject 04 (`subject04*.mnc`, tissue labels), used to build the ground-truth maps of the simulations. |
| `invivo_dir` | yes | Folder with the in-vivo data. The entries of `invivo` are relative to it. |
| `results_dir` | yes | Folder where all results are written: `simulations/tau_<tau>/` (Monte Carlo experiments) and `in_vivo/tau_<tau>/` (in-vivo reconstructions), each with one folder per dataset (`realization_<j>`, or `test` and `retest`) and method (`t2srr`, `t2srr_no_te1`, `t2spring`). Created if missing. |
| `cache_dir` | no | Cached refocusing matrices, slice-profile weights and SEPG dictionaries. Default: `<results_dir>/cache`. |
| `gt_dir` | no | Ground-truth maps and masks of the Monte Carlo experiments (`ground_truth_res1.0mm.pt`). Default: `<results_dir>/gt`. |
| `figures_dir` | no | Figures and summary tables. Default: `<results_dir>/figures`. |

Entries of `invivo` (paths relative to `invivo_dir`):

| Key | Description |
|---|---|
| `test_images_dir`, `retest_images_dir` | Folders with the motion-corrected, intensity-normalized LR MS-MESE images of the test and retest datasets (NIfTI, one 4D file per slice orientation, echoes along the last axis, sorted by file name). |
| `template` | HR template defining the reconstruction grid. |
| `brain_mask` | Brain mask on the HR grid, used for the reconstruction. |
| `brain_mask_bet` | Brain mask used in the in-vivo analysis. |
| `wm_mask`, `gm_mask` | WM and GM masks on the HR grid (binarized at 0.5 when loaded). |
| `raw_images_dir` | Input folder of `normalize_image_range.py`: all LR MS-MESE images (test and retest), not normalized. |
| `normalized_images_dir` | Output folder of `normalize_image_range.py` (normalized images and `normalization.json`, with sigma); input folder of `run_motion_correction.py`. |
| `registration_brain_mask` | Brain mask used for the registration. |
| `registration_output_dir` | Output folder of the registration. |

Keys that point to a folder end in `_dir`; all other keys point to a single file.

**File format.** All in-vivo images and masks are NIfTI files, either uncompressed (`.nii`) or compressed (`.nii.gz`); both are accepted everywhere. In each image folder (`raw_images_dir`, `normalized_images_dir`, `test_images_dir`, `retest_images_dir`), every `.nii`/`.nii.gz` file is read as one LR MS-MESE image: a 4D volume with the echoes along the last axis (16 echoes in the article), one file per slice orientation, in the order of the sorted file names. The first file is the reference image (the transverse image in the article), so name the files accordingly (e.g. a numeric prefix); the folders must not contain other NIfTI files. The template, the brain masks and the WM/GM masks are 3D volumes on the HR grid. All outputs are written as `.nii.gz`.

## Quick test (demo mode)

`python test.py` runs all scripts once, in the order of the Usage section below, with reduced settings: a coarse
dictionary (B1+ in steps of 0.05, R2 in steps of 0.5 1/s), 2 Monte Carlo realizations with tau_rho = 0.01 and
0.1, 2 L-BFGS iterations in the MAP estimation and 4 iterations in the motion correction. It uses the input data
set in `paths.json` and writes everything to `<results_dir>/demo` (results, figures, registered images and one
log per script), so the results of the full runs are not touched; the demo dictionary is saved in `cache_dir`
with the suffix `_demo`. After each script, `test.py` checks that the expected outputs exist and finally prints a
summary (exit code 0 if all steps pass).

```bash
python test.py                       # all steps on GPU 0, from a clean demo folder
python test.py --gpu 3               # on another GPU
python test.py --steps in_vivo analyze_in_vivo --keep   # selected steps, reusing the previous demo results
```

The demo results only show that the code runs; with two iterations and a coarse dictionary they do not reproduce
the article. The time-bandwidth product selection (`select_tbw.py`, Table A1) is tested with TBW = 2 only. On a new
machine, the first run also computes the symbolic refocusing matrix and the ground truth, which are cached in
`cache_dir` and `gt_dir` for all later runs.

## Usage

The main settings (number of echoes, echo spacing, time-bandwidth product, regularization, number of
iterations, CUDA device) are defined at the top of each script, with the values used in the article.

### 1. Dictionary

```bash
python create_dictionary.py
```

Computes the SEPG dictionaries (B1+ from 0.6 to 1.4, R2 from 0.05 to 35 1/s) for the time-bandwidth products of
the article, `tb = 2` (used for the results) and `4, 6, 8` (selection of the time-bandwidth product, Table A1,
`select_tbw.py`), and stores them in `cache_dir`; existing dictionaries are loaded, not recomputed. Use
`--tbw` to build selected values only, e.g. `python create_dictionary.py --tbw 2`. The symbolic refocusing
matrices are computed once and cached as well (this may take a while the first time).

### 2. Simulations

```bash
python run_simulations.py --gpu 0 --exp_nums 0-49 --no-analyze_res   # reconstructions (can be split over GPUs)
python run_simulations.py --gpu 0                                     # all 50 realizations: statistics
python analyze_simulations.py
```

`run_simulations.py` builds the ground truth from BrainWeb, simulates M = 4 LR MS-MESE images with Rician
noise for each Monte Carlo realization and reconstructs them with T2-SRR, T2-SRR without the first echo and
T2-SPRING. Realizations can be distributed over several runs with `--exp_nums` (e.g. `10-20 25`) or
`--batch_idx`/`--total_batches`; existing results are loaded instead of recomputed. By default
(`--analyze_res`) it also computes the voxel-wise statistics (bias, SD, RMSE) and the goodness of fit used by
`analyze_simulations.py`. For realization 0, the B1+ map from the global minimum of each voxel is saved as
well (Fig. A2). The ground truth is saved once in `gt_dir`, so the analysis scripts (`analyze_simulations.py`,
`select_tau.py`) do not need a GPU. `analyze_simulations.py` writes one file per figure and table of the
article (Figures 2-4 and A2e, Tables 1-2) to `<figures_dir>/simulations`; use `--taus_pd` to analyze runs
with another tau_rho.

To select the regularization parameter, run the simulations for realizations 0-9 with
`taus_list = [1e-4, 1e-3, 1e-2, 1e-1, 1]` in `run_simulations.py`, then run `select_tau.py`, which selects, for
each method, the tau_rho that maximizes the median SSIM between the estimated and ground-truth T2 maps within
the brain mask (Appendix A4, Table A2):

```bash
python select_tau.py --exp_nums 0-9
```

### 3. In vivo

0. **Masks** (outside this repository, Appendix A5.1): WM, GM and brain masks on the HR grid of the template, in
   the reference frame (the transverse image of the test dataset), set as `wm_mask`, `gm_mask`, `brain_mask`.
1. **Time-bandwidth product** (Table A1).

   ```bash
   python create_dictionary.py      # if not run yet: dictionaries of tb = 2, 4, 6, 8
   python select_tbw.py
   ```

   `select_tbw.py` repeats the T2-SPRING dictionary-based initialization on the reference image of the in-vivo
   test dataset (first file of `raw_images_dir`) for each candidate time-bandwidth product (TBW; `tb` in the other scripts),
   with the dictionary and the slice profile of the super-resolution operator of that TBW, and selects the TBW
   with the lowest mean relative fit residual within WM u GM. The table is saved in
   `<figures_dir>/in_vivo/tbw_selection.txt`. Set the selected value as `tb` in `run_simulations.py` and
   `run_in_vivo.py`, and as `--tb` of `normalize_image_range.py` and `run_motion_correction.py` (2 in the
   article). The selection is scale invariant and the reference image is kept fixed by the registration, so it
   runs on the raw images, before steps 2 and 3, which then use the selected value.
2. **Intensity normalization and noise.** `python normalize_image_range.py` divides all LR MS-MESE images in
   `raw_images_dir` (test and retest) by one common factor, the median first-echo signal of the reference image
   (first file) within its LR WM mask, and writes them with the same names and headers to
   `normalized_images_dir`. It then estimates the noise standard deviation sigma of the normalized images with
   MP-PCA (DIPy) on the reference image (`--no-sigma-reference-only`: on all images, sigma averaged over them,
   as in the article; `--no-mppca` to skip, `--sigma` to give a value) and saves the factor, sigma and the SNR in
   `normalized_images_dir/normalization.json`. `run_motion_correction.py` and `run_in_vivo.py` read sigma from
   this file (override: `--sigma`, `std_noise`).
   The article estimated sigma with MRtrix3 `dwidenoise` (sigma = 0.0278); DIPy's MP-PCA is provided as a
   built-in alternative and may give a different value. To reproduce the
   article, run `python normalize_image_range.py --no-mppca --sigma 0.0278`, or estimate sigma with
   `dwidenoise` on the normalized images and pass it with `--sigma`.
3. **Registration.** `python run_motion_correction.py` jointly registers the normalized LR MS-MESE images (test
   and retest) and writes them to `registration_output_dir` with updated headers (files `mc_*`). The maps are
   initialized by dictionary matching on the reference image (mono-exponential dictionary: run
   `create_dictionary.py` first) and regularized with the TV of the main framework (`--tau-rho`; tau_R2 from
   Eq. 17). Two optimization schemes are available: `--scheme joint` (maps and motion updated together after
   `--map-only-steps` iterations) and `--scheme bcd` (block coordinate descent, alternating `--bcd-map-steps`
   map iterations and `--bcd-motion-steps` motion iterations). Copy the registered test and retest images to
   the folders set as `test_images_dir` and `retest_images_dir`.
4. **Reconstruction and analysis.**

   ```bash
   python run_in_vivo.py
   python analyze_in_vivo.py
   ```

   `analyze_in_vivo.py` writes one file per figure and table of the article (Figures 5-7, Table 3) to
   `<figures_dir>/in_vivo`.

### Recomputing results

Dictionary-based initializations and reconstructions are saved and loaded again in later runs. After
changing a setting, set `force_dictionary` and/or `force_map` to `True` in `run_simulations.py` or
`run_in_vivo.py` to recompute them, or remove the corresponding `tau_<tau>` folder.

## Data availability

The in-vivo data (test–retest MS-MESE images and MPRAGE) are available on Zenodo:
https://doi.org/10.5281/zenodo.25525279 (CC BY 4.0). The folder `images/` of the dataset can be set directly as
`raw_images_dir` in `paths.json` (see the dataset README). The BrainWeb anatomical models can be obtained from
https://brainweb.bic.mni.mcgill.ca/brainweb/.

## License

T2-SPRING is free software, distributed under the GNU General Public License v3.0 (see `LICENSE`), the same
license as ImWIP, on which it builds. The PyTorch wrapper of the ImWIP warping operators (`utils.py`,
section 5) is part of imwip_torch (https://github.com/snipdome/imwip_torch), also under GPL-3.0.

The figures use the Navia and vikO color maps of the Scientific colour maps by Fabio Crameri (Crameri, 2018,
https://doi.org/10.5281/zenodo.1243862), installed with the cmcrameri package (MIT License). T2 maps are
shown with the logarithm-processed Navia color map, as recommended by Fuderer et al. (2025), Magnetic Resonance
in Medicine 93, 490-506, https://doi.org/10.1002/mrm.30290; B1+ maps with the cyclic vikO color map.
