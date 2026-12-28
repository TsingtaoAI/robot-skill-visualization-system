import io, math, struct, unittest, wave
if __package__:
    from .play_wav import attenuate_wav
else:
    from play_wav import attenuate_wav

class AudioGainTests(unittest.TestCase):
    def wav(self, width=2):
        raw=io.BytesIO()
        with wave.open(raw,'wb') as w:
            w.setnchannels(1);w.setsampwidth(width);w.setframerate(16000)
            w.writeframes(struct.pack('<800h',*[int(16000*math.sin(i*.2)) for i in range(800)]) if width==2 else bytes([128]*800))
        return raw.getvalue()
    def test_actual_pcm_is_quieter_with_same_format_and_duration(self):
        source=self.wav();result,level=attenuate_wav(source,.2)
        self.assertAlmostEqual(level['output_rms']/level['input_rms'],.2,delta=.001)
        with wave.open(io.BytesIO(source)) as a,wave.open(io.BytesIO(result)) as b:
            self.assertEqual(a.getparams(),b.getparams())
    def test_silence_stays_silent_in_unsigned_eight_bit_wav(self):
        _,level=attenuate_wav(self.wav(1),.2)
        self.assertEqual(level['output_rms'],0)
    def test_invalid_gain_cannot_accidentally_amplify_audio(self):
        for value in (-1,1.1,float('nan'),float('inf'),True,'0.2'):
            with self.assertRaises(ValueError):attenuate_wav(self.wav(),value)
    def test_zero_mutes_and_unity_preserves_samples(self):
        original=self.wav()
        self.assertEqual(attenuate_wav(original,0)[1]['output_rms'],0)
        self.assertEqual(attenuate_wav(original,1)[0],original)

if __name__=='__main__':unittest.main()
