"""Quick end-to-end test of all scripts, in demo mode.

Runs every script of the repository in the order of the README, with reduced settings (environment variable
T2SPRING_DEMO=1, see utils.DEMO):
  - create_dictionary.py      coarse dictionary (B1+ in steps of 0.05, R2 in steps of 0.5 1/s);
  - run_simulations.py        2 Monte Carlo realizations, tau_rho = 0.01 and 0.1, 2 L-BFGS iterations;
  - select_tau.py             selection between these two tau_rho values;
  - analyze_simulations.py    figures and tables of the simulations;
  - select_tbw.py             time-bandwidth product on the raw in-vivo images, demo dictionary of TBW = 2 only;
  - normalize_image_range.py  intensity normalization and sigma (MP-PCA) of the in-vivo LR images;
  - run_motion_correction.py  4 Adam iterations (2 maps only);
  - run_in_vivo.py            2 L-BFGS iterations;
  - analyze_in_vivo.py        figures and tables of the in-vivo data.
The input data are those set in paths.json (BrainWeb and the in-vivo data). All outputs go to <results_dir>/demo
(results, figures, registered images, logs); the demo dictionary is saved in cache_dir with the suffix _demo.
The refocusing matrices in cache_dir and the ground truth in gt_dir are shared with the full runs: if they do not
exist yet, they are computed (the symbolic refocusing matrix takes a while the first time).

After each step, the script checks that the expected output files exist. The demo results only test that the
code runs: with two iterations and a coarse dictionary they are not meant to reproduce the article.

Usage:
    python test.py                         # all steps, on GPU 0, from a clean demo folder
    python test.py --gpu 3                 # on GPU 3
    python test.py --steps simulations     # selected steps only (see --help for the names)
    python test.py --keep                  # keep the previous demo results (the scripts then reload them)
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
TAU = 0.01                       # tau_rho analyzed (results folder tau_0.01)

# steps: name -> (script, arguments, expected outputs relative to <results_dir>/demo)
METHODS = ('t2srr', 't2srr_no_te1', 't2spring')
STEPS = {
    'dictionary': ('create_dictionary.py', [], []),
    'simulations': ('run_simulations.py', ['--gpu', '0'],
                    [f'simulations/tau_{t:g}/{k}_{m}.pt' for t in (0.01, 0.1) for m in METHODS
                     for k in ('stats', 'last_realization', 'gof')]
                    + ['simulations/tau_0.01/realization_0/t2spring/global_min/B1_hat.nii.gz']),
    'select_tau': ('select_tau.py', [], ['figures/simulations/tau_selection_SSIM_realizations0-1.txt']),
    'analyze_simulations': ('analyze_simulations.py', [],
                            [f'figures/simulations/{n}_{TAU}.{e}' for n, e in
                             (('fig2_t2_b1_maps', 'png'), ('fig2_t2_b1_maps', 'txt'), ('fig3_t2_mc_metrics', 'png'),
                              ('fig3_t2_mc_metrics', 'txt'), ('table2_chi2', 'txt'), ('fig4a_chi2_maps', 'png'),
                              ('fig4b_chi2_per_echo', 'png'), ('figA2e_b1_global_min_smooth', 'png'))]),
    'select_tbw': ('select_tbw.py', [], ['figures/in_vivo/tbw_selection.txt']),
    'normalize': ('normalize_image_range.py', [], ['normalized/normalization.json']),
    'motion_correction': ('run_motion_correction.py', [], ['registration/registration_results.npz']),
    'in_vivo': ('run_in_vivo.py', [],
                [f'in_vivo/tau_{TAU:g}/stats_{m}.pt' for m in METHODS]
                + [f'in_vivo/tau_{TAU:g}/{d}/{m}/{f}' for d in ('test', 'retest') for m in METHODS
                   for f in ('T2_hat.nii.gz', 'T20_hat.nii.gz', 'gof.pt')]),
    'analyze_in_vivo': ('analyze_in_vivo.py', [],
                        [f'figures/in_vivo/{n}_{TAU}.{e}' for n, e in
                         (('fig5_t20_t2_b1_maps', 'png'), ('fig6_t2_test_retest', 'png'), ('table3', 'txt'),
                          ('fig7a_chi2_map', 'png'), ('fig7b_chi2_per_echo', 'png'))]),
}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--gpu', type=int, default=0, help='CUDA device used by all scripts')
parser.add_argument('--steps', nargs='+', choices=list(STEPS), default=list(STEPS),
                    help='steps to run (default: all, in this order)')
parser.add_argument('--keep', action='store_true',
                    help='keep the results of a previous demo run instead of starting from a clean demo folder')
parser.add_argument('--stop-on-error', action='store_true', help='stop at the first step that fails')
args = parser.parse_args()

# demo mode for this process (paths) and for every script; the scripts see the chosen GPU as cuda:0
# MPLBACKEND=Agg: figures are only saved, no window opens (also over SSH with X forwarding)
env = dict(os.environ, T2SPRING_DEMO='1', CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONUNBUFFERED='1', MPLBACKEND='Agg')
os.environ['T2SPRING_DEMO'] = '1'
sys.path.insert(0, REPO_DIR)
from utils import get_paths, dictionary_path  # noqa: E402  (after setting T2SPRING_DEMO)

demo_dir = get_paths()['results_dir']
assert os.path.basename(demo_dir) == 'demo', demo_dir
STEPS['dictionary'][2].append(os.path.relpath(dictionary_path(16, 2.0), demo_dir))

if not args.keep:
    # clean start: demo results and demo dictionary only (never the results of the full runs)
    shutil.rmtree(demo_dir, ignore_errors=True)
    for f in glob.glob(os.path.join(get_paths()['cache_dir'], '*_demo.pt')):
        os.remove(f)
log_dir = os.path.join(demo_dir, 'logs')
os.makedirs(log_dir, exist_ok=True)
print(f'Demo outputs: {demo_dir}\n')

summary = []
for name in [s for s in STEPS if s in args.steps]:
    script, script_args, expected = STEPS[name]
    log_path = os.path.join(log_dir, f'{name}.log')
    print(f'===== {name}: CUDA_VISIBLE_DEVICES={args.gpu} python {script} {" ".join(script_args)} (log: {log_path})',
          flush=True)                       # the script sees physical GPU args.gpu as cuda:0
    t0 = time.time()
    with open(log_path, 'w') as log:
        proc = subprocess.Popen([sys.executable, script, *script_args], cwd=REPO_DIR, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write('    ' + line)
            log.write(line)
        proc.wait()
    elapsed = time.time() - t0
    missing = [p for p in expected if not os.path.exists(os.path.join(demo_dir, p))]
    ok = proc.returncode == 0 and not missing
    note = '' if ok else (f'exit code {proc.returncode}' if proc.returncode else f'{len(missing)} missing outputs')
    summary.append((name, ok, elapsed, note))
    for p in missing:
        print(f'    MISSING: {p}')
    print(f'===== {name}: {"OK" if ok else "FAILED (" + note + ")"} in {elapsed / 60:.1f} min\n', flush=True)
    if not ok and args.stop_on_error:
        break

print('Summary')
for name, ok, elapsed, note in summary:
    print(f'  {name:22s} {"OK" if ok else "FAILED":7s} {elapsed / 60:6.1f} min  {note}')
n_failed = sum(not ok for _, ok, _, _ in summary)
print(f'\n{len(summary) - n_failed} of {len(summary)} steps passed; logs in {log_dir}')
sys.exit(1 if n_failed else 0)
