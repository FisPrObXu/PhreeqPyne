"""Reproduce H-A1 using a frozen Pyneral candidate and its verified Windows runtime."""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

HOME = Path(__file__).resolve().parent
PROTOCOL = json.loads((HOME / 'protocol.json').read_bytes())
PRIMARY = ['H04A', 'H08A', 'H16A', 'H04B', 'H08B', 'H16B', 'C04A', 'C08A']
TIME = ['T08A', 'T08B']


def require(condition, what):
    if not condition:
        raise ValueError(what)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def config(case):
    require(case in PROTOCOL['configs'], case)
    grid = case[:3]
    settings = json.loads((HOME / 'scenario.json').read_bytes())
    settings['experiment'].update(grid=grid, faces_um=PROTOCOL['faces_um'][grid])
    settings['phase_selection']['n_shells'] = settings['particle']['n_shells'] = int(grid[1:])
    if grid.startswith('C'):
        settings['experiment']['cold_targets_s'] = [1800, 2700, 3150, 3600]
    if grid == 'T08':
        settings['numerics']['overrides']['solver_dt_max_s'] = 900
    # The archived A-only controls were emitted without a terminal newline.
    data = (json.dumps(settings, indent=2) + ('' if grid.startswith('C') else '\n')).encode()
    require(digest(data) == PROTOCOL['configs'][case], 'configuration hash ' + case)
    return data


def install(candidate, runtime):
    sys.path.insert(0, str(candidate))
    os.environ.update(PYNERAL_RUNTIME=str(runtime), PYNERAL_PILOT_CHC_RATE='off',
                      PHREEQPYNE_AUDIT_SCALE_MODE='legacy', OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    import phreeqpyne
    from phreeqpyne.particle.runtime import verify_runtime
    require(Path(phreeqpyne.__file__).resolve().parent == candidate / 'phreeqpyne', 'candidate source')
    require(verify_runtime() == PROTOCOL['runtime'], 'runtime')
    return verify_runtime()


def faces_function(settings):
    import numpy as np

    def faces(radius_m, n_shells, mesh_power=1.0):
        fractions = np.asarray(settings['experiment']['faces_um'], float) / 50.0
        require(len(fractions) == n_shells + 1 and abs(radius_m - 50e-6) < 1e-15 and mesh_power == 1., 'grid')
        require(fractions[0] == 0 and fractions[-1] == 1 and np.all(np.diff(fractions) > 0), 'ordered faces')
        return fractions * radius_m

    return faces


def options(case, path, hours):
    return argparse.Namespace(action='run', hours=hours, resume_dir=None, interval_s=600,
                              series=case[-1], audit='legacy', config=path, import_v70=False,
                              interrupt_at=None)


def prepare_function(original):
    def prepare(opts, runner, runtime):
        template, entry = original(opts, runner, runtime)
        for key in ('runtime', 'resources', 'sources'):
            require(entry[key] == PROTOCOL[key], key)
        require(not entry['pilot_bulk_chc']['enabled'], 'unexpected bath reaction')
        meta = template['experiment']
        cold = meta.get('cold_targets_s', [1800, 3600])
        entry['targets_s'] = sorted(set(entry['targets_s'] + list(map(float, cold)) + [14400.]))
        entry['diagnostic_experiment'] = {**meta, 'source_hash': digest(Path(__file__).read_bytes())}
        return template, entry

    return prepare


def worker_case(case, hours, candidate, runtime, cfg):
    files = install(candidate, runtime)
    from phreeqpyne.particle import geometry, worker
    from phreeqpyne.particle.model import trajectory
    require(cfg.read_bytes() == config(case), 'case config')
    require(Path.cwd() == cfg.parent / case[-1], 'isolated case directory')
    opts = options(case, cfg, hours)
    with contextlib.ExitStack() as scope:
        scope.enter_context(patch.object(geometry, 'shell_faces', faces_function(json.loads(cfg.read_bytes()))))
        scope.enter_context(patch.object(worker, 'prepare', prepare_function(worker.prepare)))
        _, trial = worker.prepare(opts, trajectory, files)
        print('H-A1', case, trial['targets_s'], flush=True)
        worker.run(opts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['prepare', 'run', '_worker'])
    p.add_argument('cases', nargs='*')
    p.add_argument('--candidate', type=Path, default=HOME / 'candidate/src')
    p.add_argument('--runtime', type=Path, default=HOME / 'runtime/win-x64')
    p.add_argument('--hours', type=int, choices=(4, 24), default=24)
    p.add_argument('--out', type=Path, default=Path('runs'))
    args = p.parse_args()
    cases = args.cases or PRIMARY
    require(len(cases) == len(set(cases)), 'duplicate case')
    candidate, runtime = args.candidate.resolve(strict=True), args.runtime.resolve(strict=True)
    root = args.out.resolve()
    if args.action == '_worker':
        require(len(cases) == 1, 'one child case')
        case = cases[0]
        worker_case(case, args.hours, candidate, runtime, root / case[:3] / (case[-1] + '.json'))
        return
    files = install(candidate, runtime)
    from phreeqpyne.particle import worker
    from phreeqpyne.particle.model import trajectory
    for case in cases:
        data = config(case)
        cfg = root / case[:3] / (case[-1] + '.json')
        out = cfg.parent / case[-1]
        require(not out.exists(), 'case already exists ' + case)
        cfg.parent.mkdir(parents=True, exist_ok=True)
        if cfg.exists():
            require(cfg.read_bytes() == data, 'unexpected existing input')
        else:
            with cfg.open('xb') as f:
                f.write(data)
        opts = options(case, cfg, args.hours)
        template, info = prepare_function(worker.prepare)(opts, trajectory, files)
        radii = faces_function(template)(50e-6, info['shells'])
        print(case, digest(data), info['targets_s'], 'radii_um', (radii * 1e6).tolist(), flush=True)
        if args.action == 'prepare':
            continue
        out.mkdir()
        cmd = [sys.executable, '-B', '-X', 'utf8', str(Path(__file__).resolve()), '_worker', case,
               '--candidate', str(candidate), '--runtime', str(runtime), '--out', str(root),
               '--hours', str(args.hours)]
        with cfg.with_suffix('.log').open('x', encoding='utf8') as log:
            ret = subprocess.run(cmd, cwd=out, stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), check=False)
        with cfg.with_suffix('.exit.json').open('x', encoding='utf8') as receipt:
            json.dump(dict(case=case, hours=args.hours, input_sha256=digest(data),
                           exit_code=ret.returncode), receipt, indent=2)
        ret.check_returncode()


if __name__ == '__main__':
    main()
