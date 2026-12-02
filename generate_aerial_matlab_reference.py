#!/usr/bin/env python3
"""Generate a DL reference by running the original Aerial 5GModel .m files."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from reference_vectors import PROFILE, SCHEMA, load_vector, compare

MODEL = '5GModel/nr_matlab'
FILES = ('shared/add_CRC_LUT.m', 'pxsch/code_block_segment.m',
         'pxsch/LDPC_encode.m', 'pxsch/load_Tanner.m', 'pxsch/compute_core_pairity.m',
         'pxsch/compute_ext_pairity.m', 'pxsch/compute_check.m', 'pxsch/rate_match.m',
         'pxsch/Tanner_BG1.mat', 'pxsch/crcTable.mat', 'pxsch/genPdsch.m', 'pxsch/loadTable.m')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def model_provenance(root):
    paths = [f'{MODEL}/{name}' for name in FILES]
    git = ['git','-c',f'safe.directory={root}','-C',str(root)]
    commit = subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()
    subprocess.run(git+['ls-files','--error-unmatch','--',*paths],check=True,stdout=subprocess.DEVNULL)
    if subprocess.check_output(git+['status','--porcelain','--',*paths],text=True).strip():
        raise RuntimeError('Aerial reference source/table files differ from the checked-out commit')
    return commit, {path:sha((root/path).read_bytes()) for path in paths}


def literal(path):
    return "'"+Path(path).resolve().as_posix().replace("'","''")+"'"


def pack_bits(bits):
    if len(bits)%8 or any(b not in (0,1) for b in bits):
        raise ValueError('Invalid binary bit stream')
    return bytes(sum(b<<i for i,b in enumerate(bits[j:j+8])) for j in range(0,len(bits),8))


def generate(root, engine, engine_kind, vector_path, dest, output):
    commit, hashes = model_provenance(root)
    prior,payload,prior_expected,prior_digest = load_vector(vector_path)
    dest.mkdir(parents=True,exist_ok=False)
    raw = dest/'input.bin'
    raw.write_bytes(payload)
    driver = Path(__file__).resolve().parent
    expr = f'addpath({literal(driver)}); generate_aerial_matlab_reference({literal(root/MODEL)}, {literal(raw)}, {literal(dest)});'
    command = [engine,'--quiet','--no-init-file','--no-site-file','--eval',expr] if engine_kind=='octave' else [engine,'-batch',expr]
    with (dest/'reference-engine.log').open('w',encoding='utf-8') as log:
        subprocess.run(command,check=True,cwd=dest,stdout=log,stderr=subprocess.STDOUT)
    stage_lengths={'tb_crc':9504,'cb':9856,'ldpc':29568,'final':14400}
    stages={}
    for name,size in stage_lengths.items():
        bits=(dest/(name+'.bits')).read_bytes()
        if len(bits)!=size or any(b not in (0,1) for b in bits):
            raise ValueError(f'Invalid official {name} output')
        stages[name]={'bits':size,'sha256':sha(bits)}
    expected = pack_bits((dest/'final.bits').read_bytes())
    provenance=dict(generator='NVIDIA Aerial 5GModel/nr_matlab',engine=engine_kind,
                    engine_version=(dest/'engine-version.txt').read_text().strip(),
                    aerial_commit=commit,source_sha256=hashes,
                    stages=stages,input_sha256=sha(payload),seed=prior['provenance'].get('seed'),
                    reference_input_vector_sha256=prior_digest)
    record=dict(schema=SCHEMA,profile=PROFILE,input_bits=9480,output_bits=14400,
                input_format='raw_tb_bytes',output_format='packed_lsb0',provenance=provenance,
                input_hex=payload.hex(),expected_hex=expected.hex())
    with output.open('x',encoding='utf-8') as out:
        json.dump(record,out,indent=2);out.write('\n')
    load_vector(output)
    # Extra diagnostic only: previous reference is not used to generate the official result.
    report=dict(aerial_commit=commit,engine=engine_kind,engine_version=provenance['engine_version'],
                prior_reference_comparison=compare(expected,prior_expected))
    (dest/'crosscheck.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aerial-root',type=Path,required=True)
    p.add_argument('--engine-kind',choices=('octave','matlab'),default='octave')
    p.add_argument('--engine')
    p.add_argument('--input-vector',type=Path,required=True)
    p.add_argument('--work-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    generate(a.aerial_root.resolve(),a.engine or ('octave-cli' if a.engine_kind=='octave' else 'matlab'),
             a.engine_kind,a.input_vector.resolve(),a.work_dir.resolve(),a.output.resolve())


if __name__=='__main__':main()
