"""Display geometry, source aging and bounded off-thread publishing."""
import json
import math
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from .nav_display import display_packet, DisplayPublisher, SourceProgress


class DisplayTests(unittest.TestCase):
    def sample(self):
        return dict(state='localizing', wall_time=time.time(), source_stamp=10.,
                    map_to_odom=[2., 3., math.pi/2], map_tf_stamp=10.,
                    cloud_age_s=.1, map_pose=[2., 5., math.pi/2],
                    scan=dict(stamp=9.8, world_xy=[[1., 0.], [2., 0.]]))

    def test_scans_use_acquisition_odom_and_current_map_transform(self):
        s=self.sample()
        p=display_packet(s, 'nav', 'map', 'boot')
        self.assertEqual(p['xy'], [[2., 4.], [2., 5.]])
        self.assertAlmostEqual(p['scan_age_s'], .3)
        s['map_pose']=[100., 100., 0.]
        self.assertEqual(display_packet(s,'nav','map','boot')['xy'], p['xy'])

    def test_stopped_stale_tf_and_frozen_scan_never_look_current(self):
        for change in [dict(state='stopped'),dict(map_tf_stamp=8.),
                       dict(cloud_age_s=None),dict(map_to_odom=None)]:
            p=display_packet(dict(self.sample(),**change),'n','m','b')
            self.assertIsNone(p['pose'])
            self.assertFalse(p['xy'])
        s=self.sample();s['source_stamp']=12.;s['map_tf_stamp']=12.
        p=display_packet(s,'n','m','b')
        self.assertIsNotNone(p['pose'])
        self.assertFalse(p['xy'])
        self.assertGreater(p['scan_age_s'],2.)

    def test_display_is_bounded_and_does_not_mutate_perception(self):
        s=self.sample();s['scan']['world_xy']=[[1.,2.]]*5000
        before=json.dumps(s)
        p=display_packet(s,'n','m','b')
        self.assertLessEqual(len(p['xy']),720)
        self.assertLess(len(json.dumps(p)),64000)
        self.assertEqual(json.dumps(s),before)

    def test_repeated_source_stamps_and_clock_rollback_do_not_refresh_display(self):
        progress=SourceProgress();s=self.sample()
        first=progress.apply(display_packet(s,'n','m','b'),100.)
        self.assertIsNotNone(first['pose'])
        repeated=progress.apply(display_packet(s,'n','m','b'),102.)
        self.assertIsNone(repeated['pose'])
        self.assertFalse(repeated['xy'])
        s['source_stamp']=9.;s['map_tf_stamp']=9.;s['scan']['stamp']=8.8
        rollback=progress.apply(display_packet(s,'n','m','b'),102.1)
        self.assertIsNone(rollback['pose'])
        self.assertFalse(rollback['xy'])
        s['source_stamp']=12.;s['map_tf_stamp']=12.;s['scan']['stamp']=11.8
        recovered=progress.apply(display_packet(s,'n','m','b'),102.2)
        self.assertIsNotNone(recovered['pose'])
        self.assertTrue(recovered['xy'])

    def test_blocked_writer_cannot_block_mapper_and_mailbox_keeps_latest(self):
        with tempfile.TemporaryDirectory() as folder:
            entered,release=threading.Event(),threading.Event()
            original=Path.write_text
            def blocked(path,*args,**kw):
                entered.set();release.wait(2)
                return original(path,*args,**kw)
            with patch.object(Path,'write_text',blocked):
                publisher=DisplayPublisher(folder,'map')
                try:
                    publisher.offer(self.sample())
                    self.assertTrue(entered.wait(1))
                    for stamp in range(100):
                        s=self.sample();s['wall_time']=stamp
                        publisher.offer(s)
                    self.assertEqual(publisher.latest['wall_time'],99)
                finally:
                    release.set();publisher.close()
            self.assertFalse(publisher.thread.is_alive())


if __name__=='__main__':unittest.main()
