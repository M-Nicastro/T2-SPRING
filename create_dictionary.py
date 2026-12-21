"""SEPG and mono-exponential (SE) dictionaries (Appendix A2.1).

For each B1+ value of the grid, the echo modulation matrix Upsilon(B1+) (Eqs. 28-30) is computed from the SLR
excitation and refocusing profiles (Appendix A1); the SEPG echo trains (Eq. 3, rho = 1) are then evaluated for
every R2 value of the grid. The mono-exponential echo trains (Eq. 2) are stored as well. The result is saved in
cache_dir (paths.json) and loaded by the other scripts. Optionally, the dictionary is plotted (Figure A1c,d).

By default, the dictionaries of all time-bandwidth products of the article are built: tb = 2 (used for the
results) and 4, 6, 8 (selection of the time-bandwidth product, Table A1, select_tbw.py). Existing dictionaries
are loaded, not recomputed. The dictionary of each tb is plotted and saved; the figures are shown together at the end.
    python create_dictionary.py              # tb = 2, 4, 6, 8
    python create_dictionary.py --tbw 2      # selected time-bandwidth products only, e.g. --tbw 2 4
"""

import argparse
import torch as tc
from utils import (echo_modulation_matrix, echo_times, echo_train_model, dictionary_path, get_paths, DEMO)
import numpy as np
import os

# ---- settings ---------------------------------------------------------------------------------------------
dtype = tc.float32
device_number = 0               # CUDA device
device = 'cuda:' + str(device_number)
useTorch = True
override_dictionary = False     # True: recompute the dictionary even if it exists
override_Gamma = False          # True: recompute the cached echo modulation matrices even if they exist
numEchoes = 16                  # N
_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_parser.add_argument('--tbw', type=float, nargs='+', default=[2.] if DEMO else [2., 4., 6., 8.],
                     help='time-bandwidth products of the SLR pulses (default: 2 4 6 8, as in the article)')
tbw_list = _parser.parse_args().tbw   # time-bandwidth products of the SLR pulses
plot_dictionary = True          # plot the dictionary of each tb (Figure A1c,d), all shown at the end

def build_dictionary(tb, plot):
    """Builds (or loads) the SEPG and SE dictionaries of one time-bandwidth product tb; plot: Figure A1c,d."""
    dict_file_path = dictionary_path(numEchoes, tb)     # slice_thickness_ratio = 1.2, ftype = 'ls'
    print(f'SEPG dictionary: {dict_file_path}')

    # echo times TE_n = n * deltaTE [ms]
    deltaTE = 10. * tc.ones(1, dtype=dtype, device=device)
    TE = echo_times(deltaTE, numEchoes, device)

    # R2 grid [1/ms]: 0.05 to 35 1/s in steps of 0.05 1/s (V = 700)
    R2_min, R2_max, R2_step = 0.00005, 0.03500, 0.00005
    R2_values = tc.arange(R2_min, R2_max + R2_step, R2_step, dtype=dtype, device=device)[:,None]
    Nd_R2 = R2_values.numel()

    # B1+ grid: 0.6 to 1.4 in steps of 0.005 (U = 161)
    B1_min, B1_max, B1_step = 0.60, 1.40, 0.005

    if DEMO:                        # test.py: coarse grids, R2 in steps of 0.5 1/s (V = 70), B1+ in steps of 0.05 (U = 17)
        R2_step, B1_step = 0.0005, 0.05
        R2_values = tc.arange(R2_min, R2_max + R2_step / 2, R2_step, dtype=dtype, device=device)[:, None]
        Nd_R2 = R2_values.numel()
    B1_values = tc.arange(B1_min, B1_max + B1_step / 2, B1_step, dtype=dtype, device=device)[:, None]
    Nd_B1 = B1_values.numel()


    if os.path.isfile(dict_file_path) and not override_dictionary:
        dict_data = tc.load(dict_file_path, map_location=device, weights_only=True)
        sepg_dict = dict_data['sepg_dict']
        se_dict = dict_data['se_dict']
        wGamma = dict_data['wGamma']
        B1_values = dict_data['B1_values']
        R2_values = dict_data['R2_values']

    else:
        PD_n = tc.ones(1, dtype=dtype, device=device)       # rho = 1: echo trains without amplitude scaling

        # ---- SEPG dictionary (Nd_R2, Nd_B1, numEchoes) -------------------------------------------------------
        # wGamma[b] = Upsilon(B1+_b), averaged over the slice profile (Eq. 30); cached per B1+ value in cache_dir
        wGamma = tc.zeros((Nd_B1,numEchoes,numEchoes), dtype=dtype, device=device)
        sepg_dict = tc.zeros((Nd_R2, Nd_B1, numEchoes), dtype=dtype, device=device)

        for nb, B1_n in enumerate(B1_values):
            print(f'B1+ value {nb + 1} of {Nd_B1} (echo modulation matrices: computed once, then cached)', end='\r', flush=True)
            wGamma_nb = echo_modulation_matrix(B1_n, numEchoes, tb=tb, override_Gamma=override_Gamma, dtype=dtype, device=device)
            wGamma[nb] = wGamma_nb
            for nr, R2_n in enumerate(R2_values):
                T2_decay_sEPG = lambda PD, R2: echo_train_model(PD, R2, deltaTE=deltaTE, numEchoes=numEchoes, wGamma=wGamma_nb.unsqueeze(0), B1_idx=0, reshape=False).ravel()
                s_epg_n = T2_decay_sEPG(PD_n, R2_n)
                sepg_dict[nr, nb] = s_epg_n

        # ---- mono-exponential (SE) dictionary (Nd_R2, 1, numEchoes), used by T2-SRR -----------------------------
        se_dict = tc.zeros((Nd_R2, 1, numEchoes), dtype=dtype, device=device)
        for nr, R2_n in enumerate(R2_values):
            T2_decay_se = lambda PD, R2: echo_train_model(PD, R2, deltaTE=deltaTE, numEchoes=numEchoes, reshape=False).ravel()
            se_n = T2_decay_se(PD_n, R2_n)
            se_dict[nr, 0] = se_n

        # the echo trains are stored unnormalized; load_sepg_dictionary normalizes them to unit 2-norm
        dict_data = {
            'sepg_dict': sepg_dict,
            'se_dict': se_dict,
            'B1_values': B1_values,
            'R2_values': R2_values,
            'wGamma': wGamma
        }

        tc.save(dict_data, dict_file_path)
        print(f'\nSEPG dictionary saved: {dict_file_path}')


    if plot:
        # ---- Figure A1c,d: (c) T2 fixed, B1+ varying | (d) B1+ fixed, T2 varying ---------------------------------
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        # ---- settings ---------------------------------------------------------------
        T2_FIXED   = 80.                           # [ms] panel A, between the WM and GM reference values
        B1_TARGETS = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2)      # panel A

        B1_FIXED   = 1.0                            # panel B
        T2_TARGETS = (40., 60., 80., 100., 150., 250.)  # [ms] panel B
        SHOW_SE    = True    # dashed mono-exponential (SE) reference curves
        ZOOM_A_ON_SEPG = False   # True: panel A y range follows the SEPG curves only (the SE tail may fall below it)
        FIG_NAME   = os.path.join(get_paths()['figures_dir'], f'sepg_dictionary_B1_T2_tb_{tb}_sliceThicknessRatio_1.2_d1_0.01_d2_0.01')
        SAVE_FIG   = True

        # ---- helpers ----------------------------------------------------------------
        def to_np(x):
            """Torch tensor (any device) or array -> flat float64 numpy array."""
            if hasattr(x, 'detach'):
                x = x.detach().cpu().numpy()
            return np.asarray(x, dtype=np.float64).ravel()

        def nearest_idx(grid, value, name, unit=''):
            """Index of the grid value closest to `value`; warns if the match is not exact."""
            idx = int(np.argmin(np.abs(grid - value)))
            if not np.isclose(grid[idx], value, rtol=1e-2):
                print(f'[warning] {name}={value}{unit} not on grid; using {grid[idx]:.4g}{unit}')
            return idx

        def normalize(curves):
            """2-norm normalisation of each echo train, as in the dictionary matching."""
            curves = np.atleast_2d(curves)
            return curves / np.linalg.norm(curves, axis=-1, keepdims=True)

        def tight_ylim(ax, curves, pad=0.06):
            """y range fitted to the given curves, with a small relative margin."""
            lo, hi = np.min(curves), np.max(curves)
            d = (hi - lo) * pad
            ax.set_ylim(lo - d, hi + d)

        te   = to_np(TE)                 # [ms]
        r2   = to_np(R2_values)          # [1/ms]
        b1   = to_np(B1_values)
        sepg = sepg_dict.detach().cpu().numpy() if hasattr(sepg_dict, 'detach') else np.asarray(sepg_dict)
        se   = se_dict.detach().cpu().numpy()   if hasattr(se_dict, 'detach')   else np.asarray(se_dict)
        # sepg: (Nd_R2, Nd_B1, numEchoes), se: (Nd_R2, 1, numEchoes)

        # ---- data for panel A: T2 fixed, B1+ varying --------------------------------
        iR2_A  = nearest_idx(r2, 1. / T2_FIXED, 'R2', ' 1/ms')
        iB1_A  = [nearest_idx(b1, v, 'B1') for v in B1_TARGETS]
        curves_A = normalize(sepg[iR2_A, iB1_A, :])
        se_A     = normalize(se[iR2_A, 0, :])[0]

        # ---- data for panel B: B1+ fixed, T2 varying --------------------------------
        iB1_B  = nearest_idx(b1, B1_FIXED, 'B1')
        iR2_B  = [nearest_idx(r2, 1. / t2, 'R2', ' 1/ms') for t2 in T2_TARGETS]
        curves_B = normalize(sepg[iR2_B, iB1_B, :])
        se_B     = normalize(se[iR2_B, 0, :])
        T2_B     = 1. / r2[iR2_B]        # actual T2 of the selected grid points [ms]

        # ---- style of the article figures (DejaVu Sans, mathtext) ----------------------
        mpl.rcParams.update({
            'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
            'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5,
            'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
            'legend.title_fontsize': 8.5, 'axes.linewidth': 0.8,
            'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
            'xtick.direction': 'out', 'ytick.direction': 'out',
            'pdf.fonttype': 42, 'ps.fonttype': 42,        # editable text in PDF/EPS
            'savefig.dpi': 600,
        })
        cols_A = mpl.colormaps['viridis'](np.linspace(0.05, 0.85, len(iB1_A)))
        cols_B = mpl.colormaps['plasma'](np.linspace(0.05, 0.85, len(iR2_B)))

        def add_se_legend(ax):
            """Second legend (lower left) explaining the dashed mono-exponential curves."""
            if not SHOW_SE:
                return
            ax.add_artist(ax.get_legend())
            ax.legend(handles=[Line2D([], [], color='0.35', lw=1.0, ls='--')],
                    labels=['mono-exponential (SE)'], frameon=False, loc='lower left',
                    handlelength=1.8)

        line_kw = dict(lw=1.4, marker='o', ms=2.8, mec='none')
        se_kw   = dict(lw=1.0, ls='--', zorder=1)

        # double-column width (180 mm); separate y axes, panel A zoomed on the decay
        fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 2.9), sharey=False,
                                constrained_layout=True)
        try:                                    # window title: the tb of this figure
            fig.canvas.manager.set_window_title(f'SEPG dictionary, tb = {tb:g}')
        except AttributeError:                  # non-interactive backends have no window
            pass

        # panel A
        ax = axes[0]
        if SHOW_SE:
            ax.plot(te, se_A, color='0.35', **se_kw)
        for c, i, col in zip(curves_A, iB1_A, cols_A):
            ax.plot(te, c, color=col, label=f'{b1[i]:.1f}', **line_kw)
        ax.set_title(rf'$T_2$ = {1. / r2[iR2_A]:.0f} ms')
        ax.legend(title=r'$B_1^+$', frameon=False, loc='upper right', handlelength=1.8)
        add_se_legend(ax)

        # panel B
        ax = axes[1]
        for c, s, t2, col in zip(curves_B, se_B, T2_B, cols_B):
            if SHOW_SE:
                ax.plot(te, s, color=col, alpha=0.6, **se_kw)
            ax.plot(te, c, color=col, label=f'{t2:.0f}', **line_kw)
        ax.set_title(rf'$B_1^+$ = {b1[iB1_B]:.1f}')
        ax.legend(title=r'$T_2$ [ms]', frameon=False, loc='upper right', handlelength=1.8)
        add_se_legend(ax)

        # shared formatting
        ylab = 'Normalized signal [a.u.]'
        for ax, lab in zip(axes, 'AB'):
            ax.set_xlabel(r'$\mathit{TE}$ [ms]')
            ax.set_ylabel(ylab)
            ax.set_xlim(0, te.max() + te[0])
            ax.set_xticks(np.arange(0, te.max() + 1, 40))
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(True, lw=0.4, color='0.88')
            ax.set_axisbelow(True)
            ax.text(-0.02, 1.04, lab, transform=ax.transAxes, fontsize=12,
                    fontweight='bold', ha='right', va='bottom')

        # y ranges: panel A fitted to its curves, panel B from zero
        if SHOW_SE and not ZOOM_A_ON_SEPG:
            tight_ylim(axes[0], np.vstack([curves_A, se_A[None]]))
        else:
            tight_ylim(axes[0], curves_A)
        axes[1].set_ylim(bottom=0)

        if SAVE_FIG:
            for ext in ('png',):                    # add 'pdf' or 'tiff' for other formats
                kw = {'pil_kwargs': {'compression': 'tiff_lzw'}} if ext == 'tiff' else {}
                fig.savefig(f'{FIG_NAME}.{ext}', bbox_inches='tight', **kw)
        if DEMO:
            plt.close(fig)                          # test.py: saved only, no window
        # otherwise the figure stays open: all figures are shown together at the end of the script


for tb in tbw_list:
    print(f'===== time-bandwidth product tb = {tb:g} =====')
    build_dictionary(float(tb), plot=plot_dictionary)

if plot_dictionary and not DEMO:
    import matplotlib.pyplot as plt
    plt.show()                          # the figures of all tb together (each one is also saved in figures_dir)
