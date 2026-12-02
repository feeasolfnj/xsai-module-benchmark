#!/usr/bin/env python3
"""Convert the independently cross-checked full-encoding HDF5 case to portable JSON.

Run this only on the reference-generation host (requires h5py/numpy).
The device under test never generates its own expected answer.
"""
import argparse
import hashlib
import json
from pathlib import Path

from reference_vectors import PROFILE, SCHEMA, load_vector


def convert(source, metadata, output):
    import h5py
    import numpy as np

    meta = json.loads(metadata.read_text())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if (meta.get('vector_sha256') != digest or
            meta.get('full_encoding_reference') is not True or
            sorted(meta.get('reference_algorithms', [])) != ['sionna', 'thangaraj'] or
            type(meta.get('official_reference_crosscheck')) is not bool):
        raise ValueError('Missing or inconsistent independent reference provenance')
    with h5py.File(source, 'r') as f:
        for k, v in dict(A=9480,C=2,F=152,G=14400,Qm=2,RV=0,Nl=1,Nref=138318,
                         BG=1,K=4928,nV_parity=46).items():
            if int(f[k][()].flat[0]) != v:
                raise ValueError(f'Unexpected HDF5 configuration: {k}')
        raw = f['TbPayloadBytes'][()]
        final = f['FinalCodedBits'][()]
        if raw.shape != (1,1185) or raw.dtype != np.uint8:
            raise ValueError('Unexpected raw TB data shape or data type')
        if final.shape != (1,14400) or not np.all((final == 0) | (final == 1)):
            raise ValueError('Unexpected reference bitstream')
        payload = raw.tobytes()
        expected = np.packbits(final.astype(np.uint8), bitorder='little').tobytes()
    record = dict(schema=SCHEMA, profile=PROFILE, input_bits=9480, output_bits=14400,
                  input_format='raw_tb_bytes', output_format='packed_lsb0',
                  provenance=dict(generator=meta['reference_generator'],
                                  algorithms=meta['reference_algorithms'],
                                  source_sha256=digest, seed=meta['seed'],
                                  official_reference_crosscheck=meta['official_reference_crosscheck']),
                  input_hex=payload.hex(), expected_hex=expected.hex())
    with output.open('x',encoding='utf-8') as f:
        json.dump(record,f,indent=2)
        f.write('\n')
    load_vector(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('metadata',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    convert(a.source,a.metadata,a.output)


if __name__ == '__main__':
    main()
