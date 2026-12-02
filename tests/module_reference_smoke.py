#!/usr/bin/env python3
"""Execute reference-vector checks for available real benchmark backends."""
import argparse,json,subprocess,sys,tempfile,struct
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
METRICS=('DL','UL','dft','idft','estimation','measurement','symbol','llr')

def vector_path(metric,seed):
    return ROOT/f'examples/reference-dl-aerial-z224-seed{seed}.json' if metric=='DL' else ROOT/'examples/reference-suite'/f'reference-{metric.lower()}-seed{seed}.json'

def corrupted(path,dest):
    v=json.loads(path.read_text());raw=bytearray.fromhex(v['expected_hex']);kind=v.get('comparison',{}).get('kind','bits')
    if kind=='bits':raw[0]^=1
    else:
        code='h' if kind=='i16' else 'i';old=struct.unpack_from('<'+code,raw)[0]
        struct.pack_into('<'+code,raw,0,old+1000 if old<=30000 else old-1000)
    v['expected_hex']=raw.hex();v['provenance']['negative_test']='deliberately corrupted expected answer'
    dest.write_text(json.dumps(v));return dest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,8),default=1);p.add_argument('--cpus');p.add_argument('--negative',action='store_true')
    p.add_argument('--metrics',nargs='+',choices=METRICS,default=METRICS)
    p.add_argument('--seed',type=int,choices=(20261022,0),default=20261022)
    a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    results=[]
    def run(metric,vec,directory,negative=False):
        cmd=[sys.executable,str(ROOT/'bench.py'),'run',metric,'--threads',str(a.threads),
             '--warmup','0','--cycles','off','--reference-vector',str(vec),'--out',str(directory)]
        if a.cpus:cmd+=['--cpus',a.cpus]
        if metric in ('DL','UL'):cmd+=['--trials','1']
        elif metric in ('dft','idft'):cmd+=['--iterations','1','--batches','1']
        else:cmd+=['--seconds','0.02']
        proc=subprocess.run(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
        (out/(directory.name+'.log')).write_text(proc.stdout,encoding='utf-8')
        report=directory/'reference-verification.json'
        detail=json.loads(report.read_text()) if report.exists() else {'reason':'no independent result; inspect log'}
        expected='failed' if negative else 'passed'
        ok=detail.get('status')==expected and proc.returncode==(2 if negative else 0)
        if negative:ok=ok and not (directory/'summary.json').exists()
        result=dict(metric=metric,case='negative' if negative else 'positive',status='passed' if ok else 'failed',returncode=proc.returncode,verification=detail)
        results.append(result);print(f"{metric} {result['case']}: {result['status']} {detail}",flush=True);return ok
    for metric in a.metrics:
        path=vector_path(metric,a.seed)
        ok=run(metric,path,out/metric)
        if ok and a.negative:
            with tempfile.TemporaryDirectory() as tmp:run(metric,corrupted(path,Path(tmp)/'wrong.json'),out/(metric+'-negative'),True)
    (out/'summary.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    return int(any(r['status']=='failed' for r in results))

if __name__=='__main__':raise SystemExit(main())
