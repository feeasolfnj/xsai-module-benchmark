"""Portable, independent reference vectors (no GPU or HDF5 required to verify)."""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

SCHEMA = 'xsai.dl-reference.v1'
PROFILE = dict(rb=50, carrier_rb=106, mcs=9, symbols=13, dmrs_count=1,
               dmrs_groups=2, tbslbrm=184424)
MODULE_SCHEMA = 'xsai.module-reference.v1'
PUSCH_PROFILE = dict(rb=50, carrier_rb=106, fft=2048, symbols=13, dmrs_mask=1057,
                     qm=4, layers=1, rx_antennas=1, output_shift=12)
UL_PROFILE = dict(rb=50,carrier_rb=106,mcs=9,symbols=13,dmrs_count=2,qm=2,rv=0,
                  payload_bits=9480,coded_bits=14400)
PROFILES = {'UL':UL_PROFILE,'dft':{'points':2048,'scale':'unitary'},
            'idft':{'points':2048,'scale':'unitary'},'llr':{'re':600,'padded_re':608,'qm':4},
            'estimation':PUSCH_PROFILE,'measurement':PUSCH_PROFILE,'symbol':PUSCH_PROFILE}
def pusch_input_size(rb):
    return 2*13*rb*12*4 + (13*rb*12-3*rb*6)*4*2 + 106*4

LAYOUTS = {
    'UL':('payload_u8_then_coded_llr_i16le',1185+14400*2,'raw_tb_bytes',1185,'bits',0),
    'dft':('iq_i16le',8192,'iq_i16le',8192,'i16',8),
    'idft':('iq_i16le',8192,'iq_i16le',8192,'i16',8),
    'llr':('rx_then_magnitude_i16le_padded',608*8,'llr_i16le',4800,'i16',0),
    'estimation':('pusch_active_slot_v1',pusch_input_size(50),'dmrs_central_iq_i16le',3*568*4,'i16',300),
    'measurement':('pusch_active_slot_v1',pusch_input_size(50),'power_noise_rssi_cqi_i32le',16,'i32',2),
    'symbol':('pusch_active_slot_v1',pusch_input_size(50),'llr_then_valid_comp_i16le',27600*2+6900*4,'i16',1),
}

def vector_metric(v):
    return 'DL' if v.get('schema')==SCHEMA else v.get('metric')


def load_vector(path):
    data = Path(path).read_bytes()
    v = json.loads(data)
    if not isinstance(v, dict):
        raise ValueError('Reference must be a JSON object')
    metric=vector_metric(v)
    if v.get('schema')==SCHEMA:
        if v.get('profile') != PROFILE or v.get('input_bits') != 9480 or v.get('output_bits') != 14400:
            raise ValueError('Unsupported DL reference workload')
        inf,ins,outf,outs='raw_tb_bytes',1185,'packed_lsb0',1800
    elif v.get('schema')==MODULE_SCHEMA and metric in LAYOUTS:
        if v.get('profile')!=PROFILES[metric]:raise ValueError('Unsupported module reference profile')
        inf,ins,outf,outs,kind,tolerance=LAYOUTS[metric]
        if v.get('comparison')!={'kind':kind,'tolerance':tolerance}:raise ValueError('Unsupported comparison policy')
    else:raise ValueError('Unsupported reference schema or metric')
    if v.get('input_format')!=inf or v.get('output_format')!=outf:
        raise ValueError('Unexpected reference layout')
    if not isinstance(v.get('provenance'), dict) or not v['provenance'].get('generator'):
        raise ValueError('Missing reference provenance')
    if not isinstance(v.get('input_hex'),str) or not isinstance(v.get('expected_hex'),str):
        raise ValueError('Input and expected output must be hex strings')
    payload, expected = bytes.fromhex(v['input_hex']), bytes.fromhex(v['expected_hex'])
    if len(payload)!=ins or len(expected)!=outs:
        raise ValueError('Reference vector byte count mismatch')
    return v, payload, expected, hashlib.sha256(data).hexdigest()


def compare(actual, expected):
    if len(actual) != len(expected):
        return dict(status='failed', expected_bytes=len(expected), actual_bytes=len(actual),
                    bit_errors=None, reason='length mismatch')
    errors = sum((a ^ b).bit_count() for a, b in zip(actual, expected))
    return dict(status='passed' if errors == 0 else 'failed', expected_bytes=len(expected),
                actual_bytes=len(actual), compared_bits=len(expected)*8, bit_errors=errors)


def compare_vector(v, actual, expected):
    metric=vector_metric(v)
    if metric=='DL' or metric=='UL':return compare(actual,expected)
    _,_,_,_,kind,tolerance=LAYOUTS[metric]
    wanted=len(expected)
    if len(actual)!=wanted:
        return dict(status='failed',reason='length mismatch',expected_actual_bytes=wanted,actual_bytes=len(actual))
    code='h' if kind=='i16' else 'i';size=struct.calcsize(code);n=len(expected)//size
    a=struct.unpack('<'+code*n,actual);b=struct.unpack('<'+code*n,expected)
    diffs=[abs(x-y) for x,y in zip(a,b)]
    bad=sum(d>tolerance for d in diffs)
    return dict(status='passed' if not bad else 'failed',compared_values=n,values_outside_tolerance=bad,
                max_abs_error=max(diffs,default=0),rmse=math.sqrt(sum(d*d for d in diffs)/n),abs_tolerance=tolerance)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    check = sub.add_parser('check', help='Compare actual packed output with independent reference')
    check.add_argument('vector', type=Path)
    check.add_argument('actual', type=Path, help='Raw packed output bytes, bit 0 first per byte')
    extract = sub.add_parser('extract', help='Export portable binary input/reference for an external adapter')
    extract.add_argument('vector', type=Path)
    extract.add_argument('directory', type=Path)
    a = p.parse_args()
    try:
        v, payload, expected, digest = load_vector(a.vector)
        if a.command == 'extract':
            a.directory.mkdir(parents=True, exist_ok=False)
            (a.directory/'input.bin').write_bytes(payload)
            (a.directory/'expected.bin').write_bytes(expected)
            print(json.dumps(dict(reference_sha256=digest,input_bytes=len(payload),
                                  expected_bytes=len(expected)),indent=2))
            return 0
        report = compare_vector(v,a.actual.read_bytes(), expected)
        report['reference_sha256'] = digest
        print(json.dumps(report, indent=2))
        return 0 if report['status'] == 'passed' else 1
    except (ValueError, OSError, KeyError, TypeError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
