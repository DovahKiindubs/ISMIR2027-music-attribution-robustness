#!/usr/bin/env python3
"""Check installed entry points and both six-run matrices without model downloads."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MODULES = (
    'cli', 'attacks.budgeted', 'attacks.prototype', 'attacks.gmm',
    'reference.clap', 'reference.muq', 'reference.extract_muq',
    'reference.build_prototypes', 'reference.fit_gmms', 'data.identity',
    'data.targets', 'data.validate_query', 'analysis.summarize',
)
with tempfile.TemporaryDirectory(prefix='music attribution smoke ') as temporary:
    work = Path(temporary)
    env = dict(os.environ, MPLCONFIGDIR=str(work / 'matplotlib'))
    for module in MODULES:
        subprocess.run([sys.executable, '-m', 'music_attribution.' + module, '--help'],
                       cwd=work, env=env, check=True, stdout=subprocess.DEVNULL)
    manifest = work / 'targets.csv'
    manifest.write_text('segment_id\nfixture\n')
    # Dry runs validate paths and command construction, not scientific input validity.
    env.update(PYTHON_BIN=sys.executable, MANIFEST=str(manifest), DRY_RUN='1',
               AI_AUDIO_ROOT=str(work), PROTO_CACHE=str(work), GMM_DIAG_CACHE=str(work),
               GMM_FULL_CACHE=str(work), OUT_ROOT=str(work / 'outputs'),
               SCORERS='proto gmm_diag gmm_full', TARGET_CLASSES='near', BUDGETS_DB='6 12')
    for name in ('05_run_e03_all.sh', '10_run_e06_muq_all.sh'):
        run = subprocess.run(['bash', str(ROOT / 'experiments/robustness_v2/pipeline' / name)],
                             cwd=work, env=env, check=True, capture_output=True, text=True)
        if 'total=6 completed=6 failed=0' not in run.stdout:
            raise RuntimeError(run.stdout)
print(f'Passed {len(MODULES)} installed module CLIs and 12 matrix commands from a different directory.')
