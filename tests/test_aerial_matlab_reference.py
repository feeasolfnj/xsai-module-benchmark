import unittest

from generate_aerial_matlab_reference import pack_bits


class MatlabReferenceAdapterTests(unittest.TestCase):
    def test_pack_lsb0(self):
        self.assertEqual(pack_bits(bytes([1,0,0,0,0,0,0,1])), bytes([0x81]))
        self.assertEqual(pack_bits(bytes([0,1,0,0,0,0,0,0])), bytes([0x02]))

    def test_reject_nonbinary_or_truncated_output(self):
        with self.assertRaises(ValueError): pack_bits(bytes([2]*8))
        with self.assertRaises(ValueError): pack_bits(bytes([0]*7))


if __name__=='__main__': unittest.main()
