"""Validation and result handling shared by the CLI and its regression tests."""
import contextlib
import csv
import os
import pathlib
import re
import statistics


class BenchError(Exception):
    pass


def coding_allocation(metric, rb=None, carrier_rb=None, ldpc_version=None):
    """Use 50 RB for CUDA_LDPC plugins, including their CPU ports, and 24 for native UL."""
    plugin = re.match(r'_(?:cuda|cpu)(?:_|$)', ldpc_version or '')
    default_rb = 24 if metric == 'UL' and not plugin else 50
    return (default_rb if rb is None else rb,
            106 if carrier_rb is None else carrier_rb)


def coding_parameters(metric, mcs=None, symbols=None, dmrs_count=None, dmrs_groups=None, tbslbrm=None):
    """DL defaults match the measured 50-RB RFsim encoding workload; UL is unchanged."""
    dl_options = (dmrs_count, dmrs_groups, tbslbrm)
    if metric != 'DL' and any(v is not None for v in dl_options):
        raise BenchError('--dl-dmrs-count, --dl-dmrs-groups and --dl-tbslbrm apply only to DL')
    result = dict(mcs=(9 if metric == 'DL' else 14) if mcs is None else mcs,
                  symbols=13 if symbols is None else symbols)
    if metric == 'DL':
        result.update(dmrs_count=1 if dmrs_count is None else dmrs_count,
                      dmrs_groups=2 if dmrs_groups is None else dmrs_groups,
                      tbslbrm=184424 if tbslbrm is None else tbslbrm)
        if not 1 <= result['dmrs_count'] <= min(4, result['symbols']):
            raise BenchError('--dl-dmrs-count must be 1..4 and no greater than --symbols')
        if result['dmrs_groups'] not in (1, 2):
            raise BenchError('--dl-dmrs-groups must be 1 or 2 (DMRS type 1)')
        if not 1 <= result['tbslbrm'] <= 2147483647:
            raise BenchError('--dl-tbslbrm must be a positive int32 value')
    return result


def cpu_list(value):
    result = set()
    try:
        for part in value.split(','):
            ends = part.split('-')
            lo, hi = (int(ends[0]), int(ends[-1]))
            if len(ends) > 2 or lo < 0 or hi < lo:
                raise ValueError()
            result.update(range(lo, hi + 1))
    except ValueError:
        raise BenchError('Invalid CPU list; use e.g. 0-7 or 0,2,4,6') from None
    if not result:
        raise BenchError('CPU list is empty')
    return sorted(result)


def select_cpus(value, threads, available=None):
    available = set(os.sched_getaffinity(0) if available is None else available)
    selected = cpu_list(value) if value else sorted(available)[:threads]
    missing = set(selected) - available
    if missing:
        raise BenchError(f'CPUs {sorted(missing)} are unavailable; allowed CPUs: {sorted(available)}')
    if not selected:
        raise BenchError('No available CPUs')
    return selected


@contextlib.contextmanager
def benchmark_lock(path='/tmp/k3-module-benchmark.lock', wait=False):
    import fcntl
    # flock does not require a writable file on Linux. Open an existing lock
    # read-only so an earlier sudo run does not break later unprivileged runs.
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        try:
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            fd = os.open(path, flags)
    with os.fdopen(fd, 'r') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise BenchError('Another benchmark is running; retry later or use --wait-lock') from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def records(log, warmup=0):
    raw, measured = [], []
    tags = ('RESULT', 'CODING_UL', 'CODING_DL', 'PMU_CYCLES', 'DFT_SLOT')
    for line in log.splitlines():
        tag = next((t for t in tags if line.startswith('[' + t + ']')), None)
        if tag is None:
            continue
        row = dict(re.findall(r'(\w+)=([^\s]+)', line))
        row['record_type'] = tag
        row['phase'] = 'warmup' if (tag.startswith('CODING_') or tag == 'DFT_SLOT') and int(row['trial']) < warmup else 'measurement'
        raw.append(row)
        if row['phase'] == 'measurement':
            measured.append(row)
    return raw, measured


def write_csv(path, rows):
    if not rows:
        return
    with pathlib.Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        writer.writerows(rows)


def summary(rows):
    result = {}
    for tag in sorted({r['record_type'] for r in rows}):
        group = [r for r in rows if r['record_type'] == tag]
        item = {'records': len(group)}
        for key in ('wall_us', 'mean_us', 'cores', 'median_batch_mean_us'):
            values = [float(r[key]) for r in group if key in r]
            if values:
                item[key] = statistics.mean(values)
        if tag == 'DFT_SLOT':
            values = sorted(float(r['wall_us']) for r in group)
            symbols = int(group[0]['symbols'])
            mean = statistics.mean(values)
            item.update(slot_mean_us=mean, slot_p50_us=statistics.median(values),
                        slot_p95_us=values[(95 * len(values) + 99) // 100 - 1],
                        slot_p99_us=values[(99 * len(values) + 99) // 100 - 1],
                        amortized_symbol_us=mean/symbols, transforms_per_second=symbols*1e6/mean)
        if tag.startswith('CODING_'):
            pairs = [(float(r['cpu_us']), float(r['wall_us'])) for r in group if 'cpu_us' in r]
            if pairs and sum(w for _, w in pairs):
                item['cores'] = sum(c for c, _ in pairs) / sum(w for _, w in pairs)
        result[tag] = item
    return result


def decoder_quality(rows, expected_mode='encoded_bpsk_awgn'):
    """Use measured trials only; successful decoding requires CRC and payload."""
    trials = [r for r in rows if r['record_type'] == 'CODING_UL' and r.get('phase') == 'measurement']
    if not trials:
        raise BenchError('Missing measured UL decoder trials')
    successes = false_positives = bit_errors = coded_bits = 0
    for row in trials:
        if row.get('input_mode') != expected_mode:
            raise BenchError('UL input protocol does not match '+expected_mode+'; rebuild UL')
        flags = [int(row[k]) for k in ('decode_success', 'crc_valid', 'payload_match')]
        success, crc, match = flags
        if any(x not in (0, 1) for x in flags) or success != (crc and match):
            raise BenchError('Inconsistent CRC/payload decoder status')
        errors, bits = int(row['uncoded_bit_errors']), int(row['coded_bits'])
        if bits <= 0 or not 0 <= errors <= bits:
            raise BenchError('Invalid uncoded BER counts')
        successes += success
        false_positives += crc and not match
        bit_errors += errors
        coded_bits += bits
    return dict(input_mode=expected_mode, measured_trials=len(trials),
                succeeded=successes, failed=len(trials)-successes,
                bler=(len(trials)-successes)/len(trials), false_positives=false_positives,
                uncoded_bit_errors=bit_errors, coded_bits=coded_bits,
                uncoded_ber=bit_errors/coded_bits,
                success_definition='crc_valid_and_payload_matches_original')


def frequency_snapshot(cpus, root=pathlib.Path('/sys/devices/system/cpu')):
    policies = {}
    for cpu in cpus:
        path = root / f'cpu{cpu}' / 'cpufreq'
        if not path.exists():
            continue
        path = path.resolve()
        if str(path) not in policies:
            policies[str(path)] = {name: (path / name).read_text().strip()
                                   for name in ('scaling_cur_freq', 'scaling_governor', 'scaling_available_frequencies')
                                   if (path / name).exists()}
    return policies


@contextlib.contextmanager
def fixed_frequency(cpus, khz, root=pathlib.Path('/sys/devices/system/cpu')):
    snapshot = frequency_snapshot(cpus, root)
    originals = []
    if khz is not None:
        if not snapshot:
            raise BenchError('CPU frequency controls are unavailable; omit --freq')
        for name, data in snapshot.items():
            path = pathlib.Path(name)
            if data.get('scaling_governor') != 'userspace':
                raise BenchError(f'{path}: --freq requires userspace governor; configure it explicitly or omit --freq')
            if str(khz) not in data.get('scaling_available_frequencies', '').split():
                raise BenchError(f'{path}: unsupported frequency {khz}; available: {data.get("scaling_available_frequencies", "unknown")}')
            setting = path / 'scaling_setspeed'
            if not setting.exists() or not os.access(setting, os.W_OK):
                raise BenchError(f'{setting}: not writable; omit --freq or use an authorized account')
            originals.append((setting, setting.read_text().strip()))
    changed = []
    try:
        for setting, original in originals:
            setting.write_text(str(khz) + '\n')
            changed.append((setting, original))
        if khz is not None:
            check_frequency(cpus, khz, root)
        yield snapshot
    finally:
        for setting, original in reversed(changed):
            setting.write_text(original + '\n')


def check_frequency(cpus, khz, root=pathlib.Path('/sys/devices/system/cpu')):
    for name, data in frequency_snapshot(cpus, root).items():
        if data.get('scaling_cur_freq') != str(khz):
            raise BenchError(f'{name}: frequency differs from requested {khz}: {data.get("scaling_cur_freq")}')
