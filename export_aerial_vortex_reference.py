#!/usr/bin/env python3
"""Serialize official MATLAB-model outputs for the existing Vortex full-DL runner."""
import argparse
from pathlib import Path

from generate_aerial_matlab_reference import pack_bits, sha
from reference_vectors import load_vector


def export(vector, stages, dest, crc_table):
    v,payload,expected,_=load_vector(vector)
    provenance=v['provenance']
    if provenance['generator']!='NVIDIA Aerial 5GModel/nr_matlab':
        raise ValueError('Expected an official Aerial model vector')
    stage_bits={}
    for name in ('tb_crc','cb','ldpc','final'):
        data=(stages/(name+'.bits')).read_bytes()
        description=provenance['stages'][name]
        if len(data)!=description['bits'] or sha(data)!=description['sha256']:
            raise ValueError(f'Unmatched official model stage: {name}')
        stage_bits[name]=data
    if pack_bits(stage_bits['final'])!=expected or sha(payload)!=provenance['input_sha256']:
        raise ValueError('Inconsistent input or final output')
    # The existing native Vortex runner also checks preparation and the
    # deinterleaved rate-selected bits. These are only storage/layout transforms.
    prepared=bytes((x>>i)&1 for x in payload for i in range(7,-1,-1))
    final=stage_bits['final']
    rate=b''.join(c[::2]+c[1::2] for c in (final[:7200],final[7200:]))
    root=dest/f"seed{provenance['seed']}"
    root.mkdir(parents=True,exist_ok=False)
    files={'raw':payload+b'\0'*3,'prepared':pack_bits(prepared)+b'\0'*3,
           'tb':pack_bits(stage_bits['tb_crc']),'cb':pack_bits(stage_bits['cb']),
           'ldpc':pack_bits(stage_bits['ldpc']),'rate':pack_bits(rate),'final':expected}
    for name,data in files.items(): (root/(name+'.bin')).write_bytes(data)
    table=crc_table.read_bytes()
    if len(table)!=(512+32)*4: raise ValueError('Unexpected 16-thread Vortex CRC implementation table')
    (dest/'crc_tables.bin').write_bytes(table)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vector',type=Path,required=True)
    p.add_argument('--stages',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--crc-table',type=Path,required=True)
    a=p.parse_args();export(a.vector,a.stages,a.out,a.crc_table)


if __name__=='__main__':main()
