"""Runs the revision analyses in order (about 1.5 to 2 h on CPU). Outputs and logs are written to this folder."""
import subprocess, sys, pathlib
here = pathlib.Path(__file__).resolve().parent
JOBS = ['step2_ablation','step2b_sensitivity','step3a_idarkvec','step3b_linear','step3c_table8','step4_baselines',
        'step5_robustness temporal','step5_robustness perm','step5_robustness loao 0 2','step5_robustness loao 1 2',
        'step6_more_seeds 0 2','step6_more_seeds 1 2','step7_settings 0 2','step7_settings 1 2','fig7_robustness','fig8_sensitivity']
for j in JOBS:
    n, *a = j.split(); print('==', j, flush=True); log = here / ('_'.join([n, *a]) + '.log')
    with open(log, 'w', encoding='utf-8') as f:
        r = subprocess.run([sys.executable, '-X', 'utf8', f'{n}.py', *a], cwd=here, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode: sys.exit(f'{j} failed, see {log.name}')
print('All steps finished.')
