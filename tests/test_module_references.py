import json,struct,tempfile,unittest
from unittest import mock
from pathlib import Path
from reference_vectors import LAYOUTS,load_vector,compare_vector,vector_metric
import bench
from bench_support import BenchError

ROOT=Path(__file__).resolve().parents[1]

class ModuleReferenceTests(unittest.TestCase):
    def test_all_vector_layouts_and_positive_negative_checks(self):
        for metric,(_,ins,_,outs,kind,tol) in LAYOUTS.items():
            with self.subTest(metric=metric):
                v,payload,expected,_=load_vector(ROOT/'examples/reference-suite'/f'reference-{metric.lower()}-seed20261022.json')
                self.assertEqual(vector_metric(v),metric);self.assertEqual((len(payload),len(expected)),(ins,outs))
                good=expected;bad=bytearray(good)
                if kind=='bits':bad[0]^=1
                else:
                    code='h' if kind=='i16' else 'i';value=struct.unpack_from('<'+code,good)[0]
                    struct.pack_into('<'+code,bad,0,value+1000 if value<30000 else value-1000)
                self.assertEqual(compare_vector(v,good,expected)['status'],'passed')
                self.assertEqual(compare_vector(v,bad,expected)['status'],'failed')
                self.assertEqual(compare_vector(v,good[:-1],expected)['status'],'failed')

    def test_policy_cannot_be_silently_weakened(self):
        v=json.loads((ROOT/'examples/reference-suite/reference-dft-seed20261022.json').read_text())
        v['comparison']['tolerance']=1000
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.json';p.write_text(json.dumps(v))
            with self.assertRaises(ValueError):load_vector(p)

    def test_ul_reference_overrides_native_24_rb_default_only_for_reference(self):
        path=ROOT/'examples/reference-suite/reference-ul-seed20261022.json'
        for plugin in ([],['--ldpc-version','_cpu_avx2']):
            a=bench.make_parser().parse_args(['run','UL','--threads','1','--reference-vector',str(path),*plugin])
            with mock.patch.object(bench.os,'sched_getaffinity',create=True), mock.patch.object(bench,'config',side_effect=BenchError('preflight sentinel')):
                with self.assertRaisesRegex(BenchError,'preflight sentinel'):bench.run(a)
            self.assertEqual((a.rb,a.mcs),(50,9))
        a=bench.make_parser().parse_args(['run','UL','--threads','1','--rb','24','--reference-vector',str(path)])
        with mock.patch.object(bench.os,'sched_getaffinity',create=True):
            with self.assertRaisesRegex(BenchError,'UL reference requires 50 RB'):bench.run(a)

    def test_single_transform_reference_rejects_slot_mode(self):
        path=ROOT/'examples/reference-suite/reference-dft-seed20261022.json'
        a=bench.make_parser().parse_args(['run','dft','--threads','1','--slot-symbols','7','--reference-vector',str(path)])
        with mock.patch.object(bench.os,'sched_getaffinity',create=True):
            with self.assertRaisesRegex(BenchError,'cannot be combined with --slot-symbols'):bench.run(a)

if __name__=='__main__':unittest.main()
