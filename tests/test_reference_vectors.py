import json
import tempfile
import unittest
from pathlib import Path

from reference_vectors import compare, load_vector, PROFILE, SCHEMA


class ReferenceTests(unittest.TestCase):
    def fixture(self):
        return dict(schema=SCHEMA, profile=PROFILE.copy(), input_bits=9480,
                    output_bits=14400, input_format='raw_tb_bytes', output_format='packed_lsb0',
                    provenance={'generator':'test fixture (not independent)'},
                    input_hex='00'*1185, expected_hex='a5'*1800)

    def write_and_load(self, vector):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'v.json'
            p.write_text(json.dumps(vector))
            return load_vector(p)

    def test_compare_exact(self):
        _,payload,expected,digest=self.write_and_load(self.fixture())
        self.assertEqual(len(payload),1185)
        self.assertEqual(len(digest),64)
        self.assertEqual(compare(expected,expected)['bit_errors'],0)
        self.assertEqual(compare(expected,expected)['status'],'passed')

    def test_compare_negative_and_length(self):
        _,_,expected,_=self.write_and_load(self.fixture())
        wrong=bytes([expected[0]^1])+expected[1:]
        self.assertEqual(compare(wrong,expected)['bit_errors'],1)
        self.assertEqual(compare(wrong,expected)['status'],'failed')
        self.assertEqual(compare(expected[:-1],expected)['status'],'failed')

    def test_reject_bad_profile_and_length(self):
        v=self.fixture(); v['profile']['mcs']=14
        with self.assertRaises(ValueError): self.write_and_load(v)
        v=self.fixture(); v['expected_hex']=v['expected_hex'][:-2]
        with self.assertRaises(ValueError): self.write_and_load(v)
        v=self.fixture(); v['output_format']='packed_msb0'
        with self.assertRaises(ValueError): self.write_and_load(v)


if __name__=='__main__': unittest.main()
