"""POP-BO runs for the paper's ablation figures, from a saved source snapshot.

Studies (all 20 seeds, 20+200 comparisons, default hyperparameters, --kernel, Matérn-5/2
by default):
- likelihood: Thurstone/probit variant on the eight benchmarks (fig:likelihood_ablation;
  the Bradley-Terry/logistic curves are the main runs).
- noise: noise ratios r in NOISE_RATIOS on the eight benchmarks (fig:noise_plot;
  r = 0 is the main run).
- dimension: Levy/Schwefel/Rosenbrock/Michalewicz in 2..15D (fig:dimension_plot;
  Levy2D and the 5D members are the main runs and are not repeated).
The main runs are POPBO_results (Matérn-5/2) or POPBO_kernel_sweep/<kernel>.

Each (study, problem, setting) is one run_popbo.py child; up to --concurrent children
run at once, each with --jobs seed workers. Restart with the same --out-root to reuse
per-seed checkpoints and the original code. status.json lists every task's state;
logs/<task>.log has per-seed progress every ten comparisons.

The concurrency can be changed while running by writing a number to <out-root>/concurrent
(read every 30 s; running tasks are never stopped). A new task only starts while
MemAvailable is at least --min-free-gb, since each task's 20 seeds peak together near
their end (~200 GB).
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'baselines_comparison'))
from protocol import (  # noqa: E402
    SYNTHETIC_BENCHMARKS, VARYING_DIMENSIONS, get_problem, noise_from_ratio, varying_dimension_names)

STUDIES = ('likelihood', 'noise', 'dimension')
KERNELS = ('matern52', 'rbf', 'matern32', 'matern12')
NOISE_RATIOS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
BENCHMARKS = [p['name'] for p in SYNTHETIC_BENCHMARKS]
SNAPSHOT_FILES = ('baselines_comparison/run_popbo.py', 'baselines_comparison/popbo_kernels.py',
                  'baselines_comparison/popbo_likelihoods.py', 'baselines_comparison/protocol.py',
                  'optimization_test_functions.py')


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def build_tasks(studies):
    tasks = []
    if 'likelihood' in studies:
        tasks += [(f'likelihood_probit_{p}', p, ['--likelihood', 'probit']) for p in BENCHMARKS]
    if 'noise' in studies:
        # Ratios that round to the same noise level (hart6D: 0.05 and 0.1 -> 0.01) write the
        # same files; keep the first so concurrent children never share a checkpoint dir.
        seen = set()
        for r in NOISE_RATIOS:
            for p in BENCHMARKS:
                key = (p, noise_from_ratio(get_problem(p), r))
                if key not in seen:
                    seen.add(key)
                    tasks.append((f'noise_r={r}_{p}', p, ['--noise-ratio', str(r)]))
    if 'dimension' in studies:
        # Schwefel 6-13D are the longest tasks (6-12 h each with Matérn-5/2); start them first.
        names = [p for p in varying_dimension_names() if p not in BENCHMARKS]
        names.sort(key=lambda p: not p.startswith('Schwefel'))
        tasks += [(f'dimension_{p}', p, []) for p in names]
    return tasks


def mem_available_gb():
    with open('/proc/meminfo') as fh:
        for line in fh:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 1024**2
    return float('inf')


def prepare_snapshot(out, config):
    snapshot = out/'source_snapshot'
    manifest_path = out/'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['config'] != json.loads(json.dumps(config)):
            raise ValueError('Existing experiment configuration differs; use a new --out-root')
        for path, expected in manifest['sha256'].items():
            if hashlib.sha256((snapshot/path).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Saved source snapshot changed: {path}')
        return snapshot
    files = {name: ROOT/name for name in SNAPSHOT_FILES}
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
    write_json(manifest_path, dict(
        created_utc=timestamp(), config=config, sha256=hashes,
        python=sys.version, executable=sys.executable,
        versions={p: version(p) for p in ('casadi', 'numpy', 'scipy', 'pandas')}))
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--studies', nargs='+', choices=STUDIES, default=list(STUDIES),
                        help='Queued in the given order.')
    parser.add_argument('--concurrent', type=int, default=4, help='run_popbo.py children at once')
    parser.add_argument('--jobs', type=int, default=20, help='seed workers per child')
    parser.add_argument('--seeds', type=int, default=20)
    parser.add_argument('--iters', type=int, default=200)
    parser.add_argument('--n-initial', type=int, default=20)
    parser.add_argument('--kernel', choices=KERNELS, default='matern52')
    parser.add_argument('--min-free-gb', type=float, default=300,
                        help='Only start a new task while MemAvailable is at least this.')
    parser.add_argument('--no-release-memory', action='store_true',
                        help="Don't pass --release-memory to run_popbo.py.")
    parser.add_argument('--out-root', type=Path, default=None,
                        help='Default: experimental_results/POPBO_paper_studies[_<kernel>].')
    parser.add_argument('--dry-run', action='store_true', help='List the tasks and exit.')
    args = parser.parse_args()
    if min(args.concurrent, args.jobs, args.seeds, args.iters) < 1 or args.n_initial < 0:
        parser.error('concurrent, jobs, seeds, iters must be positive; n-initial must be nonnegative')

    tasks = build_tasks(args.studies)
    if args.dry_run:
        for name, _, _ in tasks:
            print(name)
        print(f'{len(tasks)} tasks')
        return

    if args.out_root is None:
        suffix = '' if args.kernel == 'matern52' else f'_{args.kernel}'
        args.out_root = ROOT/f'experimental_results/POPBO_paper_studies{suffix}'
    out = args.out_root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Prevent two supervisors from writing the same experiment concurrently.
    lock = (out/'supervisor.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # The study list is not part of the config: a restart may queue a subset.
    config = dict(seeds=args.seeds, iterations=args.iters, n_initial=args.n_initial,
                  noise_ratios=NOISE_RATIOS, dimensions=list(VARYING_DIMENSIONS),
                  hparams='default', kernel=args.kernel)
    snapshot = prepare_snapshot(out, config)
    logs = out/'logs'
    logs.mkdir(exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               POPBO_SOURCE_DIR=str(snapshot/'upstream_popbo'), PYTHONUNBUFFERED='1')
    status = dict(supervisor_pid=os.getpid(), started_utc=timestamp(), concurrent=args.concurrent,
                  jobs=args.jobs, kernel=args.kernel, tasks={name: 'queued' for name, _, _ in tasks})
    concurrent_path = out/'concurrent'
    concurrent_path.write_text(f'{args.concurrent}\n')

    def current_concurrency():
        try:
            return max(1, int(concurrent_path.read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            return args.concurrent

    def save_status():
        status['updated_utc'] = timestamp()
        write_json(out/'status.json', status)

    queue, running, failed = list(tasks), {}, []
    save_status()
    waiting_for_memory = False
    while queue or running:
        status['concurrent'] = limit = current_concurrency()
        while queue and len(running) < limit:
            free_gb = mem_available_gb()
            if free_gb < args.min_free_gb:
                if not waiting_for_memory:
                    print(f'{timestamp()} MemAvailable {free_gb:.0f} GB < {args.min_free_gb:.0f} GB: '
                          f'holding {len(queue)} queued task(s)', flush=True)
                waiting_for_memory = True
                break
            waiting_for_memory = False
            name, problem, extra = queue.pop(0)
            command = [sys.executable, str(snapshot/'baselines_comparison/run_popbo.py'),
                       '--problems', problem, *extra, '--kernel', args.kernel,
                       *([] if args.no_release_memory else ['--release-memory']),
                       '--seeds', str(args.seeds),
                       '--iters', str(args.iters), '--n-initial', str(args.n_initial),
                       '--jobs', str(args.jobs), '--out-dir', str(out)]
            log = (logs/f'{name}.log').open('a')
            log.write(f'\nStarted {timestamp()}\n{" ".join(command)}\n'); log.flush()
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            running[name] = (child, log)
            status['tasks'][name] = f'running (PID {child.pid})'
            save_status()
            print(f'{name} started (PID {child.pid})', flush=True)
        time.sleep(30)
        for name, (child, log) in list(running.items()):
            code = child.poll()
            if code is None:
                continue
            log.close()
            del running[name]
            status['tasks'][name] = 'complete' if code == 0 else f'failed (exit {code})'
            if code:
                failed.append(name)
            save_status()
            print(f'{name}: {status["tasks"][name]}', flush=True)
    status['finished_utc'] = timestamp()
    save_status()
    if failed:
        raise SystemExit(f'{len(failed)} task(s) failed: {failed}')


if __name__ == '__main__':
    main()
