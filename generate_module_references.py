#!/usr/bin/env python3
"""Construct independent known-answer PHY fixtures; no tested backend is called."""
import argparse, cmath, hashlib, json, math, random, struct
from pathlib import Path
from reference_vectors import MODULE_SCHEMA,PROFILES,LAYOUTS,load_vector

DMRS={0,5,10}
def i16(values): return struct.pack('<'+'h'*len(values),*values)
def i32(values): return struct.pack('<'+'i'*len(values),*values)
def flat(pairs): return [x for pair in pairs for x in pair]
def gold(cinit,n):
    x1=[1]+[0]*30; x2=[(cinit>>k)&1 for k in range(31)]
    for k in range(1600+n-31):
        x1.append(x1[k+3]^x1[k]);x2.append(x2[k+3]^x2[k+2]^x2[k+1]^x2[k])
    return [a^b for a,b in zip(x1[1600:1600+n],x2[1600:1600+n])]
def pilot(symbol,n,amplitude):
    c=gold((1<<17)*(symbol+1),2*n)
    return [(amplitude*(1-2*c[2*k]),amplitude*(1-2*c[2*k+1])) for k in range(n)]
def active_re(rb,s): return range(1,rb*12,2) if s in DMRS else range(rb*12)
def grid_wire(rx,ch,signs,noise):return i16(flat(rx))+i16(flat(ch))+i16(signs)+struct.pack('<'+'I'*len(noise),*noise)

def make(metric,seed,official):
    r=random.Random(seed)
    provenance={'generator':'independent mathematical/3GPP known-answer model','seed':seed}
    if metric=='UL':
        v,payload,codeword,digest=load_vector(official)
        if v['provenance']['generator']!='NVIDIA Aerial 5GModel/nr_matlab':raise ValueError('UL requires original Aerial model codeword')
        llr=[-80 if (codeword[k//8]>>(k%8))&1 else 80 for k in range(14400)]
        provenance=dict(generator='NVIDIA Aerial 5GModel/nr_matlab codeword + independent noiseless LLR mapping',seed=seed,
                        source_vector_sha256=digest,aerial_commit=v['provenance']['aerial_commit'])
        return payload+i16(llr),payload,provenance
    if metric in ('dft','idft'):
        n=2048;index=17 if seed else 0;sample=complex(4096,-2048)
        x=[0]*(2*n);x[2*index:2*index+2]=[int(sample.real),int(sample.imag)]
        sign=-1 if metric=='dft' else 1
        ref=[sample*cmath.exp(sign*2j*math.pi*k*index/n)/math.sqrt(n) for k in range(n)]
        provenance.update(method='closed-form unitary complex transform of a single nonzero sample; independent of libdfts')
        return i16(x),i16([round(t) for z in ref for t in (z.real,z.imag)]),provenance
    if metric=='llr':
        rx=[r.randrange(-4096,4096) for _ in range(1216)];m=[r.randrange(1,4096) for _ in rx]
        ref=[]
        for k in range(0,1200,2):ref.extend([rx[k],rx[k+1],m[k]-abs(rx[k]),m[k+1]-abs(rx[k+1])])
        provenance.update(method='scalar 16-QAM max-log fixed-point LLR formula (I,Q,threshold-|I|,threshold-|Q|)')
        return i16(rx)+i16(m),i16(ref),provenance
    rb=50;n=rb*12;g=(13*n-3*n//2)*4
    signs=[1]*g;noise=[1000]*106
    if metric=='estimation':
        rx=[(0,0)]*(13*n);ch=[(0,0)]*(13*n)
        amplitude=4096 if seed else 2048
        for s in DMRS:
            for k,p in enumerate(pilot(s,n//2,amplitude)):rx[s*n+2*k]=p
        h=round(amplitude*math.sqrt(2));ref=[h,0]*(3*(n-32))
        provenance.update(method='3GPP 38.211 Gold/QPSK pilot, flat real channel, no noise or delay; expected central RE channel in fixed-point units',scope='DMRS symbols, active RE 16..583; not the estimator noise/delay outputs')
        return grid_wire(rx,ch,signs,noise),i16(ref),provenance
    if metric=='measurement':
        amp,hamp,noiseval=(100,100,1000) if seed else (50,200,500)
        rx=[((1 if k%2 else -1)*amp,0) for k in range(13*n)];ch=[(hamp,0)]*(13*n);noise=[noiseval]*106
        power=amp*amp;hpower=hamp*hamp
        rssi=round(10*math.log10(hpower))+30-90-1-round(10*math.log10(2048))
        cqi=round(10*math.log10(hpower/noiseval))
        # Signal/noise are derived from input; RSSI follows the OAI Q15 and gain units.
        provenance.update(method='known constant complex energy and noise; analytic signal power, noise power, RSSI and CQI in OAI fixed-point units')
        return grid_wire(rx,ch,signs,noise),i32([power,noiseval,rssi,cqi]),provenance
    if metric=='symbol':
        hs=[(r.randrange(800,2401),r.randrange(-1200,1201)) for k in range(n)]
        ch=hs*13;rx=[(r.randrange(-3000,3001),r.randrange(-3000,3001)) for k in range(13*n)]
        signs=[r.choice((-1,1)) for _ in range(g)];ref=[];comp=[]
        for s in range(13):
            for k in active_re(rb,s):
                hr,hi=hs[k];yr,yi=rx[s*n+k]
                zr=(hr*yr+hi*yi)>>12;zi=(hr*yi-hi*yr)>>12
                mag=(((hr*hr+hi*hi)>>12)*20724+16384)>>15
                comp.extend((zr,zi));ref.extend((zr,zi,mag-abs(zr),mag-abs(zi)))
        ref=[a*b for a,b in zip(ref,signs)]
        provenance.update(method='independent scalar H-conjugate multiply, fixed-point shift/magnitude, max-log LLR, DMRS RE exclusion and descrambling',scope='valid data RE compensated IQ and descrambled LLR')
        return grid_wire(rx,ch,signs,noise),i16(ref+comp),provenance
    raise ValueError(metric)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--official',type=Path,required=True);p.add_argument('--seed',type=int,default=20261022);p.add_argument('--metric',choices=tuple(LAYOUTS))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    for metric in ([a.metric] if a.metric else LAYOUTS):
        payload,expected,provenance=make(metric,a.seed,a.official)
        inf,ins,outf,outs,kind,tol=LAYOUTS[metric]
        assert len(payload)==ins and len(expected)==outs,(metric,len(payload),len(expected))
        v=dict(schema=MODULE_SCHEMA,metric=metric,profile=PROFILES[metric],input_format=inf,output_format=outf,
               comparison=dict(kind=kind,tolerance=tol),provenance=provenance,
               input_hex=payload.hex(),expected_hex=expected.hex())
        path=a.out/f'reference-{metric.lower()}-seed{a.seed}.json'
        with path.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2);f.write('\n')
        load_vector(path);print(path.name, len(payload),len(expected))

if __name__=='__main__':main()
