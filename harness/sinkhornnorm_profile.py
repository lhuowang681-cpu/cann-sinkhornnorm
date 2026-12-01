"""Optional CANN 9 msprof task-duration protocol for SinkhornNorm.

Ordinary event results remain intact. Only exact per-process launch sequences
are mapped to timed calls; missing tasks never silently become event timings.
"""
import csv
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'harness'))
from device_lock import device_lock


def attach_task_times(run, profile):
    from sinkhornnorm import block_timing, dump
    run, profile = Path(run), Path(profile)
    report = json.loads((run / 'summary.json').read_text())
    by_pid = {}
    sources = {}
    for info in profile.glob('PROF_*/host/info.json'):
        pid = int(json.loads(info.read_text())['pid'])
        rows, paths = [], []
        for path in info.parent.parent.glob('mindstudio_profiler_output/op_summary*.csv'):
            with path.open(newline='') as stream:
                rows.extend(row for row in csv.DictReader(stream) if row['Task Type'] in
                            ('AI_VECTOR_CORE', 'AI_CORE', 'MIX_AIC'))
            paths.append(str(path.relative_to(profile)))
        by_pid[pid] = sorted(rows, key=lambda row: Decimal(row['Task Start Time(us)'].strip()))
        sources[pid] = paths
    for pid, expected in report['profile_launches'].items():
        pid = int(pid)
        rows = by_pid.get(pid, [])
        if expected is None or len(rows) != expected:
            raise ValueError(f'process {pid}: profiler has {len(rows)} kernel tasks, runner reports {expected}; no timing qualification')
    roles = report['devices']
    items = [json.loads(line) for line in (run / 'results.jsonl').read_text().splitlines()]
    comparisons = []
    for item in items:
        if not item.get('timing'):
            continue
        for sample in item['samples']:
            native = sample['native']
            start, count = native['timed_start'], len(native['event_us'])
            if native['launches'] != start + count:
                raise ValueError('runner timed range does not match launch sequence')
            selected = by_pid[native['process_id']][start:start + count]
            values = [float(row['Task Duration(us)']) for row in selected]
            if len(values) != count or any(not (0 < v < float('inf')) for v in values):
                raise ValueError('missing or invalid profiled task duration')
            native['task_us'] = values
            sample['profile_task_ids'] = [row['Task ID'] for row in selected]
        item['task_timing'] = {role: block_timing([s for s in item['samples'] if s['role'] == role], 'task_us')
                               for role in roles}
        if 'base' in roles:
            ratio = item['task_timing']['base']['median_us'] / item['task_timing']['candidate']['median_us']
            rounds = []
            for start in range(0, len(item['samples']), 4):
                group = item['samples'][start:start + 4]
                medians = {r: block_timing([s for s in group if s['role'] == r], 'task_us')['median_us'] for r in roles}
                rounds.append(medians['base'] / medians['candidate'])
            item.update(task_speedup=ratio, task_round_speedups=rounds)
            comparisons.append({'index': item['index'], 'speedup': ratio, 'round_speedups': rounds,
                                **item['task_timing']})
    # Commit interpreted data only after every process and timed range matched.
    report.update(task_comparisons=comparisons, primary_metric='profiled Task Duration(us)',
                  task_profile={'path': str(profile), 'source_csv': sources,
                                'metric': 'CANN msprof Task Duration(us); includes task dispatch/execution/completion; not platform timing',
                                'ai_core_metrics': False, 'runtime_api': False})
    for item in items:
        if item['status'] != 'skipped':
            dump(run / f'case-{item["index"]:05d}' / 'result.json', item)
    (run / 'results.jsonl').write_text(''.join(json.dumps(item, allow_nan=False) + '\n' for item in items))
    dump(run / 'summary.json', report)


def profile_execute(argv, root, output, device):
    from sinkhornnorm import dump
    msprof = shutil.which('msprof')
    if not msprof:
        raise ValueError('msprof unavailable; source the current CANN environment')
    parent = output / 'profiles'
    parent.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix='profile-', dir=parent))
    # CANN rejects '%' in --output; branch workspaces contain URL-encoded '/'.
    # Collect in a unique scratch directory, then persist the complete raw data.
    scratch = Path(tempfile.mkdtemp(prefix='sinkhorn-msprof-'))
    command = [msprof, '--output=' + str(scratch), '--task-time=on', '--ai-core=off',
               '--runtime-api=off', sys.executable, 'harness/h.py',
               *[arg for arg in argv if arg != '--profile-task']]
    dump(dest / 'command.json', command)
    try:
        # Keep the existing physical-device lock through collection shutdown.
        # The profiled child reuses this inherited descriptor, as normal nested
        # devbox/harness commands already do, instead of acquiring it again.
        with device_lock(device, 'SinkhornNorm msprof collection') as descriptor:
            env = dict(os.environ, SINKHORN_PROFILED='1')
            with (dest / 'msprof.log').open('w') as log:
                result = subprocess.run(command, cwd=root, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, pass_fds=(descriptor,))
    finally:
        shutil.move(str(scratch), str(dest / 'raw'))
    log = (dest / 'msprof.log').read_text()
    matches = re.findall(r'^RUN_DIR=(.+)$', log, flags=re.MULTILINE)
    if len(matches) != 1:
        raise RuntimeError('profiling did not produce exactly one harness run; see ' + str(dest / 'msprof.log'))
    run = Path(matches[0].strip())
    print('RUN_DIR=' + str(run), flush=True)
    print('PROFILE_DIR=' + str(dest), flush=True)
    if result.returncode:
        dump(dest / 'profile.json', {'status': 'failed', 'returncode': result.returncode, 'run': str(run)})
        report = json.loads((run / 'summary.json').read_text())
        report.update(status='profile_error', profile_error='msprof or child harness failed')
        dump(run / 'summary.json', report)
        return result.returncode
    try:
        attach_task_times(run, dest / 'raw')
    except Exception as error:
        dump(dest / 'profile.json', {'status': 'mapping_failed', 'error': str(error), 'run': str(run)})
        report = json.loads((run / 'summary.json').read_text())
        report.update(status='profile_error', profile_error=str(error))
        dump(run / 'summary.json', report)
        raise
    dump(dest / 'profile.json', {'status': 'mapped', 'run': str(run)})
    return 0

