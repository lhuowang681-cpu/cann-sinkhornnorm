#!/usr/bin/env python3
"""SinkhornNorm development ABI: frozen builds, FP32 reference, coverage and A/B.

The default public_sample policy reproduces the received sample.py comparison;
local_strict remains an additional diagnostic and an explicit selectable policy.
Neither policy claims to reproduce the unavailable final online checker.
CPU PyTorch follows the statement's FP32 trajectory; it never computes candidate
outputs. Device allocation, copies, reference, poisoning and checks are outside
kernel event timing. All NPU activity holds the repository physical-device lock.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(os.environ.get('SINKHORN_OUTPUT_ROOT') or ROOT / 'output/harness/sinkhornnorm')
NAMES = ('pre', 'post', 'comb')
DISTRIBUTIONS = ('normal', 'uniform', 'constant', 'wide', 'spike', 'near_uniform',
                 'asymmetric', 'row_shift', 'extreme')
# Keep historical quick/broad/holdout selection unchanged. The new official
# sample's uniform[-50,50] input is available through explicit manifests.
ALL_DISTRIBUTIONS = (*DISTRIBUTIONS, 'uniform_wide')
CHECKERS = {'local_strict': {'name': 'local_strict', 'official': False, 'atol': 1e-4, 'rtol': 1e-4,
           'combine': 'AND, strict <; ref=0: equal gives 0, unequal gives infinity',
           'nonfinite': 'fail'},
            'public_sample': {'name': 'public_sample', 'official': False, 'atol': 1e-4, 'rtol': 1e-4,
           'combine': 'numpy.isclose(float64 actual, float64 reference, equal_nan=True)',
           'bad_fraction': 1e-4,
           'source': 'received template sample.py, 2026-10-23; final online checker unknown'}}


def dump(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Case:
    b: int
    s: int
    h: int
    iters: int
    seed: int
    distribution: str = 'normal'
    eps: float = 1e-6
    permutation: bool = False

    def validate(self):
        if not (1 <= self.b <= 128 and 1 <= self.s <= 8192 and 2 <= self.h <= 128
                and 1 <= self.iters <= 32 and self.distribution in ALL_DISTRIBUTIONS):
            raise ValueError('case outside the statement shape/iteration domain')
        if not math.isfinite(self.eps) or self.eps < 0:
            raise ValueError('local generator only covers finite nonnegative eps; zero is diagnostic, official domain is pending')

    @property
    def device_bytes(self):
        # Input + all three outputs, including native runner guards.
        return 8 * self.b * self.s * self.h * (self.h + 2) + 4 * 128


def cases_for(suite, cores=48):
    import numpy as np
    cores = max(1, cores)
    boundaries = (2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128)
    if suite == 'quick':
        cases = [Case(1, (1, 2, 7, max(1, cores - 1), cores, cores + 1, 127, 129)[j % 8],
                      h, iters, 20261023 + j * 3 + k,
                      DISTRIBUTIONS[(j + k) % len(DISTRIBUTIONS)], permutation=(j % 4 == 0))
                 for j, h in enumerate(boundaries) for k, iters in enumerate((1, 20, 32))]
        # Identical flattened input with different B,S, including maximum B and S.
        for b, s in ((1, 128), (2, 64), (128, 1)):
            cases.append(Case(b, s, 17, 3, 731, 'normal', permutation=True))
        cases.append(Case(1, 8192, 3, 1, 732, 'uniform'))
        return cases
    if suite == 'broad':
        # Exhaustive H x iters at N=1; never used as device dispatch rules.
        cases = [Case(1, 1, h, i, 110000 + h * 32 + i,
                      DISTRIBUTIONS[(h + i) % len(DISTRIBUTIONS)])
                 for h in range(2, 129) for i in range(1, 33)]
        for j, h in enumerate(boundaries):
            for n in sorted({2, max(1, cores - 1), cores, cores + 1, 2 * cores - 1, 2 * cores + 1, 257}):
                cases.append(Case(1, n, h, (1, 7, 32)[j % 3], 220000 + h * 1000 + n,
                                  DISTRIBUTIONS[j % len(DISTRIBUTIONS)], permutation=True))
        rng = np.random.default_rng(320261023)
        for _ in range(96):
            cases.append(Case(int(rng.integers(1, 9)), int(rng.integers(1, 34)),
                              int(rng.integers(2, 129)), int(rng.integers(1, 33)),
                              int(rng.integers(1, 2**31)), DISTRIBUTIONS[int(rng.integers(0, 9))],
                              float(rng.choice([1e-8, 1e-6, 1e-4])), True))
        return cases
    if suite == 'holdout':
        # Versioned, independent generator seed. If used for tuning, create a new
        # explicit manifest/seed and keep the previous one as regression evidence.
        rng = np.random.default_rng(0x5A17C0DE)
        return [Case(int(rng.integers(1, 9)), int(rng.integers(1, 66)),
                     int(rng.integers(2, 129)), int(rng.integers(1, 33)),
                     int(rng.integers(1, 2**31)), DISTRIBUTIONS[int(rng.integers(0, 9))],
                     float(rng.choice([1e-8, 1e-6, 1e-4])), True) for _ in range(96)]
    if suite == 'stress':
        return [Case(b, s, h, i, 630000 + j, 'normal') for j, (b, s, h, i) in enumerate([
            (1, 8192, 16, 1), (1, 2048, 64, 20), (1, 512, 128, 32),
            (128, 8192, 2, 1), (128, 8192, 128, 32)])]
    raise ValueError('unknown suite')


def focused_cases(b, s, h, iters, eps=1e-6):
    """One target and one-axis neighbours; these are test data, never dispatch rules."""
    center = Case(b, s, h, iters, 42, 'uniform', eps, True)
    center.validate()
    cases = [center, replace(center, seed=43, distribution='normal'),
             replace(center, seed=44, distribution='extreme')]
    for field, value, lower, upper in (('h', h, 2, 128), ('iters', iters, 1, 32)):
        for neighbour in (value - 1, value + 1):
            if lower <= neighbour <= upper:
                cases.append(replace(center, **{field: neighbour}, permutation=False))
    # Preserve B/S for the center. N±1 probes task tails independently of H/I.
    for n in (b * s - 1, b * s + 1):
        if 1 <= n <= 8192:
            cases.append(replace(center, b=1, s=n, permutation=False))
    return cases


def generate(case):
    import numpy as np
    case.validate()
    rng = np.random.default_rng(case.seed)
    shape = (case.b, case.s, case.h * (case.h + 2))
    x = rng.standard_normal(shape, dtype=np.float32)
    d, h = case.distribution, case.h
    if d == 'uniform':
        x = rng.uniform(-2, 2, size=shape).astype(np.float32)
    elif d == 'uniform_wide':
        # Match current sample.py's fresh seeded uniform generator exactly.
        x = np.random.default_rng(case.seed).uniform(-50, 50, size=shape).astype(np.float32)
    elif d == 'constant':
        x.fill(np.float32((case.seed % 9) - 4))
    elif d == 'wide':
        x *= np.float32(20)
    elif d == 'near_uniform':
        x *= np.float32(1e-5)
    elif d == 'asymmetric':
        z = x[..., 2*h:].reshape(-1, h, h)
        z += np.linspace(-8, 8, h, dtype=np.float32)[None, None, :]
        z += np.linspace(0, 4, h, dtype=np.float32)[None, :, None]
    elif d == 'row_shift':
        z = x[..., 2*h:].reshape(-1, h, h)
        z += rng.choice(np.array([-10000, -1000, 1000, 10000], dtype=np.float32),
                        size=(case.b * case.s, h, 1))
    elif d == 'spike':
        z = x[..., 2*h:].reshape(-1, h, h)
        z.fill(-40)
        for row in range(h):
            z[:, row, (3 * row + 1) % h] = 40
    elif d == 'extreme':
        levels = np.array([-1e4, -100, -80, -1, 0, 1, 80, 100, 1e4], dtype=np.float32)
        x = rng.choice(levels, size=shape)
    return np.ascontiguousarray(x)


def reference(x, case):
    # Disable the optional torch_npu entry point: reference explicitly runs on CPU.
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
    import torch
    torch.set_num_threads(1)
    with torch.no_grad():
        a = torch.from_numpy(x)
        h = case.h
        pre = torch.sigmoid(a[..., :h]) + case.eps
        post = 2 * torch.sigmoid(a[..., h:2*h])
        comb = torch.softmax(a[..., 2*h:].reshape(case.b, case.s, h, h), dim=-1) + case.eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + case.eps)
        for _ in range(case.iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + case.eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + case.eps)
        return {name: value.numpy().copy() for name, value in zip(NAMES, (pre, post, comb))}


def metrics(actual, expected, x, h, checker='public_sample'):
    import numpy as np
    if actual.shape != expected.shape:
        raise ValueError('incorrect output shape')
    a, e = actual.astype(np.float64), expected.astype(np.float64)
    finite = np.isfinite(a) & np.isfinite(e)
    with np.errstate(invalid='ignore', divide='ignore'):
        absolute = np.abs(a - e)
        relative = np.divide(absolute, np.abs(e), out=np.full_like(absolute, np.inf), where=e != 0)
    relative[(e == 0) & (a == 0)] = 0
    abs_ok = finite & (absolute < 1e-4)
    rel_ok = finite & (relative < 1e-4)
    strict_bad = ~(abs_ok & rel_ok)
    sample_bad = ~np.isclose(a, e, atol=1e-4, rtol=1e-4, equal_nan=True)
    policies = {'local_strict': {'passed': not bool(strict_bad.any()), 'bad': int(strict_bad.sum())},
                'public_sample': {'passed': int(sample_bad.sum()) <= 1e-4 * a.size,
                                  'bad': int(sample_bad.sum()), 'allowed_bad': 1e-4 * a.size}}
    bad = sample_bad if checker == 'public_sample' else strict_bad
    def number(value):
        return float(value) if math.isfinite(float(value)) else str(float(value))
    result = {'passed': policies[checker]['passed'], 'checker': checker, **policies,
              'max_abs': number(np.max(absolute)),
              'max_rel': number(np.max(relative)), 'bad_abs': int((~abs_ok).sum()),
              'bad_rel': int((~rel_ok).sum()), 'bad_either': int(strict_bad.sum()),
              'nonfinite': int((~finite).sum()), 'elements': int(a.size)}
    if bad.any():
        idx = tuple(int(v) for v in np.argwhere(bad)[0])
        token = x[idx[:2]].reshape(-1)
        result['first_failure'] = {'index': idx, 'actual': number(a[idx]), 'expected': number(e[idx]),
                                   'abs': number(absolute[idx]), 'rel': number(relative[idx]),
                                   'input_token_file': 'input.bin', 'input_token_shape': [h*(h+2)],
                                   'input_token_index': list(idx[:2]),
                                   'input_token_preview': [number(v) for v in token[:min(16, token.size)]]}
    return result


def build(args):
    source = Path(args.src).resolve()
    if not source.is_dir():
        raise ValueError('--src must be a complete development-ABI source directory')
    for name in ('sinkhornnorm.h', 'sinkhornnorm_plan.cpp', 'sinkhornnorm_resident.asc'):
        if not (source / name).is_file():
            raise ValueError('missing source: ' + name)
    sdk, arch = os.environ.get('CANN_SDK_ROOT'), os.environ.get('NPU_ARCH')
    if not sdk or not arch:
        raise ValueError('set explicit CANN_SDK_ROOT and NPU_ARCH')
    parent = OUTPUT / 'build'
    parent.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix='build-', dir=parent))
    shutil.copytree(source, dest / 'source')
    shutil.copytree(ROOT / 'harness/native/sinkhornnorm', dest / 'native')
    files = {str(f.relative_to(dest)): sha(f) for group in ('source', 'native')
             for f in (dest / group).rglob('*') if f.is_file()}
    manifest = {'source': str(source), 'files': files, 'sdk': sdk, 'arch': arch,
                'created': time.time(), 'status': 'building'}
    dump(dest / 'build.json', manifest)
    commands = [
        ['cmake', '-S', str(dest / 'native'), '-B', str(dest / 'cmake'),
         '-DCMAKE_BUILD_TYPE=Release', '-DCANN_SDK_ROOT=' + sdk, '-DNPU_ARCH=' + arch,
         '-DSINKHORN_SOURCE_DIR=' + str(dest / 'source'),
         '-DCMAKE_MODULE_PATH=' + str(Path(sdk) / 'tikcpp/ascendc_kernel_cmake/asc_modules')],
        ['cmake', '--build', str(dest / 'cmake'), '-j', str(args.jobs)]]
    print('BUILD_DIR=' + str(dest), flush=True)
    with (dest / 'build.log').open('w') as log:
        for command in commands:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                manifest['status'] = 'failed'
                dump(dest / 'build.json', manifest)
                print((dest / 'build.log').read_text()[-10000:])
                return result.returncode
    binary = dest / 'cmake/sinkhorn_runner'
    manifest.update(status='built', binary_sha256=sha(binary), binary=str(binary))
    dump(dest / 'build.json', manifest)
    print('BUILT=' + str(dest), flush=True)
    return 0


class Runner:
    def __init__(self, directory, device, logdir, lock_fd, timeout):
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory / 'build.json').read_text())
        binary = self.directory / 'cmake/sinkhorn_runner'
        if self.manifest['status'] != 'built' or sha(binary) != self.manifest['binary_sha256']:
            raise ValueError('build manifest does not match executable')
        for name, digest in self.manifest['files'].items():
            if sha(self.directory / name) != digest:
                raise ValueError('frozen source modified: ' + name)
        self.timeout = timeout
        self.stderr = (logdir / 'stderr.log').open('w')
        self.stdout = (logdir / 'stdout.log').open('w')
        env = dict(os.environ)
        env.update(ASCEND_PROCESS_LOG_PATH=str(logdir), ASCEND_GLOBAL_LOG_LEVEL='3',
                   ASCEND_PROCESS_LOG_LEVEL='3', TORCH_DEVICE_BACKEND_AUTOLOAD='0')
        self.process = subprocess.Popen([str(binary), str(device)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=self.stderr, text=True,
                                        bufsize=1, env=env, pass_fds=(lock_fd,))
        self.messages = queue.Queue()
        def reader():
            for line in self.process.stdout:
                self.stdout.write(line)
                self.stdout.flush()
                if line.startswith('{'):
                    try:
                        self.messages.put(json.loads(line))
                    except json.JSONDecodeError:
                        self.messages.put({'error': 'invalid runner JSON'})
            self.messages.put({'error': 'runner exited; see stderr.log'})
        self.thread = threading.Thread(target=reader, daemon=True)
        self.thread.start()
        try:
            self.facts = self.receive()
            self.facts['process_id'] = self.process.pid
            self.launches = None
            if self.facts.get('ready') is not True:
                raise RuntimeError('runner did not confirm physical device/resources')
        except BaseException:
            self.close()
            raise

    def receive(self):
        try:
            result = self.messages.get(timeout=self.timeout)
        except queue.Empty:
            raise TimeoutError('runner timeout; operation is not replayed') from None
        if 'error' in result:
            raise RuntimeError(result['error'])
        return result

    def run(self, case, directory, warmup, calls, mode='check'):
        if mode != 'check' and self.facts.get('protocol', 1) < 2:
            raise ValueError('timing-only sampling needs a new build with runner protocol 2')
        request = ' '.join([json.dumps(str(directory)), str(case.b), str(case.s), str(case.h),
                            str(case.iters), format(case.eps, '.9g'), str(warmup), str(calls), mode])
        self.process.stdin.write(request + '\n')
        self.process.stdin.flush()
        result = self.receive()
        result['process_id'] = self.process.pid
        self.launches = result.get('launches')
        return result

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('quit\n')
                self.process.stdin.flush()
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        self.thread.join(timeout=2)
        self.stdout.close()
        self.stderr.close()


def read_output(path, shape):
    import numpy as np
    if Path(path).stat().st_size != math.prod(shape) * 4:
        raise ValueError('output byte length mismatch: ' + str(path))
    return np.fromfile(path, dtype=np.float32).reshape(shape)


def run_and_verify(runner, case, work, x, changed, golden, changed_golden, warmup, calls,
                   checker='public_sample'):
    import numpy as np
    native = runner.run(case, work, warmup, calls)
    values = {}
    for prefix, ref, data in (('', golden, x), ('changed_', changed_golden, changed)):
        for name in NAMES:
            actual = read_output(work / (prefix + name + '.bin'), ref[name].shape)
            values[prefix + name] = metrics(actual, ref[name], data, case.h, checker)
            if 'first_failure' in values[prefix + name]:
                values[prefix + name]['first_failure']['input_token_file'] = 'changed.bin' if prefix else 'input.bin'
    invariants = ('guards_ok', 'input_unchanged', 'repeat_bitwise', 'restore_bitwise')
    finite_outputs = all(v['nonfinite'] == 0 for v in values.values())
    passed = (all(v['passed'] for v in values.values()) and finite_outputs
              and all(native.get(k) is True for k in invariants))
    permutation = None
    if case.permutation:
        # Permutation and changed-input checks are independent. Even a constant
        # matrix or N=1 still gets different contents at the same device address.
        perm_work = work / 'permutation'
        perm_work.mkdir(exist_ok=True)
        x.reshape(-1, x.shape[-1])[::-1].copy().tofile(perm_work / 'input.bin')
        changed.reshape(-1, changed.shape[-1])[::-1].copy().tofile(perm_work / 'changed.bin')
        perm_native = runner.run(case, perm_work, 0, 0)
        passed = passed and all(perm_native.get(k) is True for k in invariants)
        permutation = {}
        for name in NAMES:
            expected = read_output(work / (name + '.bin'), golden[name].shape).reshape(-1, *golden[name].shape[2:])[::-1]
            actual = read_output(perm_work / (name + '.bin'), golden[name].shape).reshape(expected.shape)
            permutation[name] = bool(np.array_equal(actual.view(np.uint32), expected.view(np.uint32)))
        passed = passed and all(permutation.values())
    if not all(math.isfinite(t) and t > 0 for t in native['event_us']):
        passed = False
    return {'passed': passed, 'outputs': values, 'native': native, 'finite_outputs': finite_outputs,
            'permutation_bitwise': permutation,
            'output_sha256': {name: sha(work / (name + '.bin')) for name in NAMES}}


def run_timed(runner, case, work, verified, warmup, calls):
    native = runner.run(case, work, warmup, calls, mode='time')
    digests = {name: sha(work / (name + '.bin')) for name in NAMES}
    matches = digests == verified['output_sha256']
    passed = (verified['passed'] and matches and native.get('guards_ok') is True
              and native.get('input_unchanged') is True and native.get('restore_bitwise') is True
              and len(native['event_us']) == calls
              and all(math.isfinite(t) and t > 0 for t in native['event_us']))
    return {'passed': passed, 'native': native, 'matches_verified_output': matches,
            'output_sha256': digests}


def timing_summary(values):
    import numpy as np
    return {'count': len(values), 'median_us': statistics.median(values),
            'min_us': min(values), 'max_us': max(values),
            'p10_us': float(np.percentile(values, 10)), 'p90_us': float(np.percentile(values, 90))}


def host_available_bytes(meminfo=Path('/proc/meminfo'), cgroup=Path('/sys/fs/cgroup')):
    # Linux MemAvailable includes reclaimable page cache. AVPHYS_PAGES only
    # counts free pages and incorrectly rejects tests after large file reads.
    try:
        fields = dict(line.split(':', 1) for line in meminfo.read_text().splitlines())
        available = int(fields['MemAvailable'].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        available = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    for directory, limit_name, usage_name, inactive_name in (
            (cgroup, 'memory.max', 'memory.current', 'inactive_file'),
            (cgroup / 'memory', 'memory.limit_in_bytes', 'memory.usage_in_bytes', 'total_inactive_file')):
        try:
            limit = int((directory / limit_name).read_text().strip())
            usage = int((directory / usage_name).read_text().strip())
            stats = dict(line.split() for line in (directory / 'memory.stat').read_text().splitlines())
            # Inactive file pages are reclaimable within the container limit.
            available = min(available, max(0, limit - usage + int(stats.get(inactive_name, 0))))
        except (OSError, ValueError):
            continue
    return available


def block_timing(samples, key='event_us'):
    blocks = [statistics.median(s['native'][key]) for s in samples]
    events = [t for s in samples for t in s['native'][key]]
    return {**timing_summary(blocks), 'unit': 'sampling block median',
            'block_medians_us': blocks, 'events': timing_summary(events)}


def available_host_memory():
    return host_available_bytes()


def resource_skip(case, args, facts, work):
    cap = min(args.max_device_mib * 1024**2, int(facts['free_hbm_bytes'] * 0.5))
    if case.device_bytes > cap:
        return f'device estimate {case.device_bytes} bytes exceeds configured/free-memory cap {cap}'
    # Inputs, reference intermediates, native snapshots and all outputs coexist.
    host_needed = case.device_bytes * 12
    available = host_available_bytes()
    if host_needed > available * 0.4:
        return f'host estimate {host_needed} bytes exceeds 40% available RAM {available}'
    if case.device_bytes * 5 > shutil.disk_usage(work).free * args.disk_free_fraction:
        return 'insufficient output filesystem headroom'
    return None


def execute(args):
    import numpy as np
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
    import torch
    sys.path.insert(0, str(ROOT / 'harness'))
    from device_lock import device_lock
    parent = OUTPUT / 'runs'
    parent.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix=args.command + '-', dir=parent))
    print('RUN_DIR=' + str(dest), flush=True)
    paired = args.command == 'pair'
    builds = {'base': args.base_build, 'candidate': args.candidate_build} if paired else {'candidate': args.build_dir}
    report = {'status': 'running', 'official_checker': False, 'checker': CHECKERS[args.checker],
              'reference': 'statement trajectory, CPU PyTorch FP32', 'suite': args.suite,
              'torch': torch.__version__, 'numpy': np.__version__, 'python': sys.version,
              'seed_policy': 'saved manifest; holdout generator v1 seed=0x5A17C0DE',
              'warmup': args.warmup, 'calls': args.calls, 'rounds': args.rounds if paired else None,
              'timing': 'ACL events around one complete Launch; per-call stream synchronization; reusable events; persistent process per role',
              'sampling': 'validate each role once per case; each timed block checks guards/input/output against verified bytes',
              'aggregation': 'median of block medians; pooled events and per-round ratios also retained',
              'passing_data_retention': 'manifest, hashes and metrics only' if args.discard_passed_data else 'all binary data',
              'profiled': os.environ.get('SINKHORN_PROFILED') == '1',
              'profile_launches': {},
              'resource_policy': {'disk_free_fraction': args.disk_free_fraction,
                                  'disk_estimate': '5 * device_bytes; unchanged fixture estimate'},
              'passed': 0, 'failed': 0, 'skipped': 0, 'diagnostic_local_strict_failed': 0,
              'comparisons': [], 'builds': {}, 'devices': {}}
    dump(dest / 'summary.json', report)
    evidence = dest / 'harness_source'
    evidence.mkdir()
    report['harness_source'] = {}
    for path in (Path(__file__), ROOT / 'harness/h.py', ROOT / 'harness/sinkhornnorm_profile.py', ROOT / 'harness/device_lock.py'):
        shutil.copy2(path, evidence / path.name)
        report['harness_source'][path.name] = sha(path)
    shape_equivalence = {}
    try:
        with device_lock(args.device, 'SinkhornNorm ' + args.command), ExitStack() as stack:
            fd = int(os.environ['CANN_NPU_LOCK_FD'])
            runners = {}
            for role, path in builds.items():
                logs = dest / role
                logs.mkdir()
                runners[role] = Runner(path, args.device, logs, fd, args.timeout)
                stack.callback(runners[role].close)
                report['builds'][role] = runners[role].manifest
                report['devices'][role] = runners[role].facts
                if args.calls and runners[role].facts.get('protocol', 1) < 2:
                    raise ValueError('rebuild both versions with runner protocol 2 before timing')
                if report['profiled']:
                    runners[role].close()
            # This SDK only collects task data from one live ACL process per
            # device. In profile mode close the previous role before switching;
            # ordinary event mode keeps its persistent processes unchanged.
            active_role, active_runner, process_index = None, None, 0
            def get_runner(role, fresh=False):
                nonlocal active_role, active_runner, process_index
                if not report['profiled']:
                    return runners[role]
                if fresh or active_role != role:
                    if active_runner is not None:
                        active_runner.close()
                    logs = dest / f'profile-process-{process_index:04d}-{role}'
                    logs.mkdir()
                    process_index += 1
                    active_runner = Runner(builds[role], args.device, logs, fd, args.timeout)
                    stack.callback(active_runner.close)
                    active_role = role
                return active_runner
            if report['profiled']:
                report['sampling'] += '; profiler uses one live ACL process and restarts on role switches'
                if args.profile_fresh_process:
                    report['sampling'] += '; every timed block uses a fresh ACL process with identical startup history'
            report['profile_fresh_process'] = bool(args.profile_fresh_process)
            facts = runners['candidate'].facts
            if paired:
                report['same_artifact_control'] = (runners['base'].manifest['binary_sha256'] == runners['candidate'].manifest['binary_sha256'])
                if any(r.facts['physical_device'] != facts['physical_device'] for r in runners.values()):
                    raise ValueError('A/B device mismatch')
            cases = ([Case(**c) for c in json.loads(Path(args.manifest).read_text())]
                     if args.manifest else selected_cases(args, facts['vector_cores']))
            for case in cases:
                case.validate()
            dump(dest / 'manifest.json', [asdict(c) for c in cases])
            report['total'] = len(cases)
            dump(dest / 'summary.json', report)
            with (dest / 'results.jsonl').open('w') as results:
                for index, case in enumerate(cases):
                    report['last_case_index'] = index
                    item = {'index': index, 'case': asdict(case)}
                    reason = resource_skip(case, args, facts, dest)
                    if reason:
                        item.update(status='skipped', reason=reason)
                        report['skipped'] += 1
                    else:
                        work = dest / f'case-{index:05d}'
                        work.mkdir()
                        x = generate(case)
                        changed = generate(replace(case, seed=case.seed + 104729, distribution='normal'))
                        x.tofile(work / 'input.bin'); changed.tofile(work / 'changed.bin')
                        golden, changed_golden = reference(x, case), reference(changed, case)
                        for prefix, values in (('golden_', golden), ('changed_golden_', changed_golden)):
                            for name, value in values.items():
                                value.tofile(work / (prefix + name + '.bin'))
                        item.update(input_sha256=sha(work / 'input.bin'), changed_sha256=sha(work / 'changed.bin'), samples=[])
                        order = ([role for round_id in range(args.rounds)
                                  for role in (('base', 'candidate', 'candidate', 'base') if round_id % 2 == 0
                                               else ('candidate', 'base', 'base', 'candidate'))] if paired else ['candidate'])
                        all_passed = True
                        item['validation'] = {}
                        for role in runners:
                            runner = get_runner(role)
                            checked = run_and_verify(runner, case, work, x, changed, golden, changed_golden,
                                                     0, 0, args.checker)
                            report['profile_launches'][str(runner.process.pid)] = runner.launches
                            identity = (role, case.b * case.s, case.h, case.iters, case.seed, case.distribution, case.eps)
                            previous = shape_equivalence.get(identity)
                            if previous and previous[0] != (case.b, case.s):
                                checked['reshape_bitwise'] = checked['output_sha256'] == previous[1]
                                checked['passed'] = checked['passed'] and checked['reshape_bitwise']
                            shape_equivalence.setdefault(identity, ((case.b, case.s), checked['output_sha256']))
                            all_passed = all_passed and checked['passed']
                            item['validation'][role] = checked
                            # Keep both roles' validation bytes independently of later samples.
                            verified = work / ('verified-' + role)
                            verified.mkdir()
                            for prefix in ('', 'changed_'):
                                for name in NAMES:
                                    shutil.copy2(work / (prefix + name + '.bin'), verified)
                        item['local_strict_passed'] = all(v['local_strict']['passed']
                            for check in item['validation'].values() for v in check['outputs'].values())
                        if not item['local_strict_passed']:
                            report['diagnostic_local_strict_failed'] += 1
                        # Failed validation has no performance qualification.
                        for sample, role in enumerate(order if all_passed and args.calls else []):
                            runner = get_runner(role, fresh=args.profile_fresh_process)
                            checked = run_timed(runner, case, work, item['validation'][role],
                                                args.warmup, args.calls)
                            report['profile_launches'][str(runner.process.pid)] = runner.launches
                            all_passed = all_passed and checked['passed']
                            item['samples'].append({'sample': sample, 'role': role, **checked})
                            # Retain each sample's numerical evidence; on failures also
                            # preserve the actual output bytes before another role runs.
                            if not checked['passed']:
                                failed = work / f'failed-{sample}-{role}'
                                failed.mkdir()
                                for name in NAMES:
                                    shutil.copy2(work / (name + '.bin'), failed)
                        item['status'] = 'passed_local' if all_passed else 'failed'
                        report['passed' if all_passed else 'failed'] += 1
                        if all_passed and args.calls:
                            item['timing'] = {role: block_timing([s for s in item['samples'] if s['role'] == role])
                                              for role in runners}
                            if paired:
                                ratio = item['timing']['base']['median_us'] / item['timing']['candidate']['median_us']
                                item['round_speedups'] = []
                                for start in range(0, len(order), 4):
                                    group = item['samples'][start:start+4]
                                    per_role = {r: block_timing([s for s in group if s['role'] == r])['median_us']
                                                for r in runners}
                                    item['round_speedups'].append(per_role['base'] / per_role['candidate'])
                                item['speedup'] = ratio
                                report['comparisons'].append({'index': index, 'speedup': ratio,
                                                              'round_speedups': item['round_speedups'],
                                                              'regression_observed': ratio < 1, **item['timing']})
                        dump(work / 'result.json', item)
                        if all_passed and args.discard_passed_data:
                            # Case inputs are reproducible from the frozen generator,
                            # manifest and seeds. Failed samples always retain bytes.
                            for binary in work.rglob('*.bin'):
                                binary.unlink()
                    results.write(json.dumps(item, allow_nan=False) + '\n'); results.flush()
                    if index % 32 == 0 or item['status'] != 'passed_local' or index + 1 == len(cases):
                        print(f'[{index+1}/{len(cases)}] pass={report["passed"]} fail={report["failed"]} skip={report["skipped"]}', flush=True)
                    dump(dest / 'summary.json', report)
            report['status'] = 'failed' if report['failed'] else ('completed_with_skips' if report['skipped'] else 'passed_local')
    except BaseException as error:
        report.update(status='execution_error', error=str(error))
        dump(dest / 'summary.json', report)
        raise
    dump(dest / 'summary.json', report)
    print(json.dumps({k: report[k] for k in ('status', 'passed', 'failed', 'skipped')}), flush=True)
    return 4 if report['failed'] else 0


def selected_cases(args, cores):
    if args.suite == 'focused':
        return focused_cases(args.b, args.s, args.h, args.iters, args.eps)
    return cases_for(args.suite, cores)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    p = subs.add_parser('build')
    p.add_argument('--operator', choices=['sinkhornnorm'], default='sinkhornnorm')
    p.add_argument('--src', required=True)
    p.add_argument('--jobs', type=int, default=4)
    for command in ('quick', 'broad', 'check', 'pair', 'plan'):
        p = subs.add_parser(command)
        p.add_argument('--operator', choices=['sinkhornnorm'], default='sinkhornnorm')
        p.add_argument('--suite', choices=['focused', 'quick', 'broad', 'holdout', 'stress'],
                       default=command if command in ('quick', 'broad') else 'focused')
        p.add_argument('--manifest', help='explicit JSON case list; overrides suite generation')
        for name in ('b', 's', 'h', 'iters'):
            p.add_argument('--' + name, type=int, help='target shape/iterations for focused suite')
        p.add_argument('--eps', type=float, default=1e-6)
        if command == 'plan':
            p.add_argument('--cores', type=int, required=True)
            p.add_argument('--out', required=True)
            continue
        p.add_argument('--device', type=int, required=True, help='physical device ID, verified by ACL')
        p.add_argument('--checker', choices=list(CHECKERS), default='public_sample')
        p.add_argument('--profile-task', action='store_true', help='also collect CANN msprof Task Duration; separate protocol from ordinary events')
        p.add_argument('--profile-fresh-process', action='store_true',
                       help='in task profile mode, start a fresh ACL process for every timed block to balance ABBA startup history')
        p.add_argument('--max-device-mib', type=int, default=256)
        p.add_argument('--disk-free-fraction', type=float, default=0.5,
                       help='fraction of currently free output disk allowed for the fixture estimate (0,1]; default 0.5')
        p.add_argument('--discard-passed-data', action='store_true',
                       help='keep frozen generator/manifest/hashes/metrics; remove passing-case .bin files')
        p.add_argument('--timeout', type=int, default=180)
        p.add_argument('--warmup', type=int, default=5 if command == 'pair' else 0)
        p.add_argument('--calls', type=int, default=10 if command == 'pair' else 0)
        p.add_argument('--rounds', type=int, default=2)
        if command == 'pair':
            p.add_argument('--base-build', required=True)
            p.add_argument('--candidate-build', required=True)
        else:
            p.add_argument('--build-dir', required=True)
    args = parser.parse_args(argv)
    if args.command == 'build':
        if args.jobs < 1:
            parser.error('jobs must be positive')
        return build(args)
    if not args.manifest and args.suite == 'focused' and any(getattr(args, k) is None for k in ('b', 's', 'h', 'iters')):
        parser.error('focused suite requires --b, --s, --h and --iters, or an explicit --manifest')
    if args.command == 'plan':
        if args.cores < 1:
            parser.error('cores must be positive')
        cases = ([Case(**c) for c in json.loads(Path(args.manifest).read_text())]
                 if args.manifest else selected_cases(args, args.cores))
        for case in cases:
            case.validate()
        dump(args.out, [asdict(c) for c in cases])
        return 0
    if args.device < 0 or args.max_device_mib < 1 or args.timeout < 1 or not (0 <= args.calls <= 10000 and 0 <= args.warmup <= 10000) or args.rounds < 1 or not (0 < args.disk_free_fraction <= 1):
        parser.error('invalid device, resource cap, timeout or call count')
    if args.command == 'pair' and args.calls == 0:
        parser.error('pair requires event samples')
    if args.profile_task:
        if args.calls == 0:
            parser.error('--profile-task requires --calls > 0')
        from sinkhornnorm_profile import profile_execute
        return profile_execute(argv, ROOT, OUTPUT, args.device)
    return execute(args)


if __name__ == '__main__':
    raise SystemExit(main())

