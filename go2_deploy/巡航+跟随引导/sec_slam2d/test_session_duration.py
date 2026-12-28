import unittest
from .session_duration import running,remaining

class DurationTests(unittest.TestCase):
    def test_navigation_has_no_one_hour_expiry(self):
        for elapsed in (0.,3599.,3600.,86400.,1e6):
            self.assertTrue(running(0,elapsed));self.assertIsNone(remaining(0,elapsed))
    def test_mapping_keeps_its_existing_time_limit(self):
        self.assertTrue(running(1200,1199));self.assertEqual(remaining(1200,1199),1)
        self.assertFalse(running(1200,1200));self.assertEqual(remaining(1200,1201),0)
