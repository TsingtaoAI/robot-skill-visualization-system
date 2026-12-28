import os,unittest
from opfollower.preview_datagrams import Codec,Assembly

class DatagramTests(unittest.TestCase):
    def test_reordered_and_duplicate_fragments(self):
        codec=Codec(os.urandom(32));rid=os.urandom(12);data=os.urandom(12345);parts=codec.fragments(rid,data);a=Assembly(codec,rid)
        self.assertIsNone(a.accept(parts[-1]));self.assertIsNone(a.accept(parts[-1]))
        for p in reversed(parts[:-1]):result=a.accept(p)
        self.assertEqual(result,data)
    def test_missing_fragment_never_returns_partial_image(self):
        codec=Codec(os.urandom(32));rid=os.urandom(12);a=Assembly(codec,rid)
        for p in codec.fragments(rid,b'x'*3000)[:-1]:self.assertIsNone(a.accept(p))
    def test_wrong_request_and_tampered_packets_rejected(self):
        codec=Codec(os.urandom(32));rid=os.urandom(12);packet=codec.fragments(rid,b'JPEG')[0]
        self.assertIsNone(Assembly(codec,os.urandom(12)).accept(packet))
        with self.assertRaises(Exception):Assembly(codec,rid).accept(packet[:-1]+bytes([packet[-1]^1]))
        with self.assertRaises(Exception):Assembly(Codec(os.urandom(32)),rid).accept(packet)
    def test_authenticated_request(self):
        codec=Codec(os.urandom(32));rid=os.urandom(12)
        self.assertEqual(codec.open(codec.request(rid)),b'Q'+rid)
if __name__=='__main__':unittest.main()
