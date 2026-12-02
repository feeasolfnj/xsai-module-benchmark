#!/usr/bin/env python3
"""Run actual DL on any supported Linux CPU, including a deliberate bad answer."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--threads',type=int,choices=(1,8),default=1)
    p.add_argument('--cpus')
    p.add_argument('--reference-family',choices=('aerial','py3gpp'),default='aerial',
                   help='Use the original Aerial MATLAB model vectors (default), or third-party cross-checks')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out=a.out.resolve()
    a.out.mkdir(parents=True,exist_ok=False)
    summary=[]
    def run(vector,label,want_errors):
        out=a.out/label
        cmd=[sys.executable,str(ROOT/'bench.py'),'run','DL','--threads',str(a.threads),
             '--warmup','0','--trials','1','--cycles','off','--reference-vector',str(vector),'--out',str(out)]
        if a.cpus:cmd+=['--cpus',a.cpus]
        result=subprocess.run(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (a.out/(label+'.log')).write_text(result.stdout,encoding='utf-8')
        verification=json.loads((out/'reference-verification.json').read_text())
        wanted='passed' if want_errors==0 else 'failed'
        metadata=json.loads((out/'metadata.json').read_text())
        if (verification['status']!=wanted or verification['bit_errors']!=want_errors or
                verification['compared_bits']!=14400 or metadata['status']!=wanted or
                result.returncode != (0 if want_errors==0 else 2) or
                (want_errors!=0 and (out/'summary.json').exists())):
            raise RuntimeError(f'Unexpected {label} result: {verification}, exit={result.returncode}')
        summary.append(dict(case=label,exitcode=result.returncode,**verification))
        print(f'{label}: {wanted}, bit_errors={want_errors}',flush=True)

    prefix='reference-dl-aerial-z224-seed' if a.reference_family=='aerial' else 'reference-dl-z224-seed'
    for seed in (20261022,42,0):
        vector=ROOT/'examples'/f'{prefix}{seed}.json'
        run(vector,f'seed{seed}',0)
    with tempfile.TemporaryDirectory() as d:
        vector=json.loads((ROOT/'examples'/f'{prefix}42.json').read_text())
        wrong=bytearray.fromhex(vector['expected_hex']);wrong[0]^=1
        vector['expected_hex']=wrong.hex()
        vector['provenance']['negative_test']='first reference bit deliberately flipped'
        negative=Path(d)/'negative.json';negative.write_text(json.dumps(vector))
        run(negative,'negative',1)
    (a.out/'reference-smoke.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':main()
