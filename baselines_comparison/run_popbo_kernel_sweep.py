"""Run RBF, then Matérn-3/2, then Matérn-1/2 using a saved source snapshot.

Each kernel completes all benchmarks before the next begins. Restart with the
same output root to reuse completed per-seed checkpoints and the original code.
The status JSON and separate kernel logs expose progress and failures.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ('rbf', 'matern32', 'matern12')


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=20)
    parser.add_argument('--seeds', type=int, default=20)
    parser.add_argument('--iters', type=int, default=200)
    parser.add_argument('--n-initial', type=int, default=20)
    parser.add_argument('--out-root', type=Path, default=ROOT/'experimental_results/POPBO_kernel_sweep')
    args = parser.parse_args()
    if min(args.jobs, args.seeds, args.iters) < 1 or args.n_initial < 0:
        parser.error('jobs, seeds, iters must be positive; n-initial must be nonnegative')
    out = args.out_root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Prevent two supervisors from writing the same experiment concurrently.
    import fcntl
    lock = (out/'supervisor.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    snapshot = out/'source_snapshot'
    config = dict(kernels=KERNELS, seeds=args.seeds, iterations=args.iters,
                  n_initial=args.n_initial, noise_ratio=0.0, hparams='default')
    manifest_path = out/'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['config'] != json.loads(json.dumps(config)):
            raise ValueError('Existing experiment configuration differs; use a new --out-root')
        for path, expected in manifest['sha256'].items():
            if hashlib.sha256((snapshot/path).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Saved source snapshot changed: {path}')
    else:
        files = {name: ROOT/name for name in (
            'baselines_comparison/run_popbo.py', 'baselines_comparison/popbo_kernels.py',
            'baselines_comparison/protocol.py', 'optimization_test_functions.py')}
        upstream = Path(os.environ.get('POPBO_SOURCE_DIR', str(Path.home()/'POP-BO/popbo')))
        files['upstream_popbo/popbo.py'] = upstream/'popbo.py'
        for name in ('LICENSE', 'LICENSE.md', 'LICENSE.txt'):
            if (upstream.parent/name).exists():
                files['upstream_popbo/'+name] = upstream.parent/name
        hashes = {}
        for relative, source in files.items():
            target = snapshot/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            hashes[relative] = hashlib.sha256(target.read_bytes()).hexdigest()
        manifest = dict(created_utc=timestamp(), config=config, sha256=hashes,
                        python=sys.version, executable=sys.executable,
                        versions={p: version(p) for p in ('casadi', 'numpy', 'scipy', 'pandas')},
                        radial_epsilon=1e-8)
        write_json(manifest_path, manifest)
    logs = out/'logs'
    logs.mkdir(exist_ok=True)
    status = dict(supervisor_pid=os.getpid(), started_utc=timestamp(), jobs=args.jobs,
                  kernels={k: 'queued' for k in KERNELS})
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               POPBO_SOURCE_DIR=str(snapshot/'upstream_popbo'), PYTHONUNBUFFERED='1')
    for kernel in KERNELS:
        command = [sys.executable, str(snapshot/'baselines_comparison/run_popbo.py'),
                   '--kernel', kernel, '--seeds', str(args.seeds), '--iters', str(args.iters),
                   '--n-initial', str(args.n_initial), '--jobs', str(args.jobs),
                   '--out-dir', str(out/kernel)]
        status.update(active_kernel=kernel, command=command, updated_utc=timestamp())
        status['kernels'][kernel] = 'running'
        with (logs/f'{kernel}.log').open('a') as log:
            log.write(f'\nStarted {timestamp()}\n'); log.flush()
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            status['runner_pid'] = child.pid
            write_json(out/'status.json', status)
            print(f'{kernel} started (PID {child.pid}); log: {logs/kernel}.log', flush=True)
            code = child.wait()
        status['kernels'][kernel] = 'complete' if code == 0 else 'failed'
        status.update(updated_utc=timestamp(), returncode=code)
        write_json(out/'status.json', status)
        if code:
            raise SystemExit(code)
    status.update(active_kernel=None, runner_pid=None, finished_utc=timestamp())
    write_json(out/'status.json', status)


if __name__ == '__main__':
    main()
