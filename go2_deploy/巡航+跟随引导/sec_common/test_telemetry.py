"""Cross-host time offsets, stale caches and consumer boundary checks."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from sec_common.telemetry import navigation_is_fresh, received_navigation
from sec_inspection.service import Inspection


def fresh(**values):
    return dict(current=dict(id="session", active=True), session_id="session", telemetry_age_s=.1, **values)


class TelemetryTests(unittest.TestCase):
    def test_wall_time_is_irrelevant(self):
        for wall in (0, 1700000000, 4102444800):
            self.assertTrue(navigation_is_fresh(fresh(wall_time=wall)))

    def test_missing_invalid_and_stale_age_are_rejected(self):
        for age in (None, -1, float("nan"), float("inf"), True, "0", 5.01):
            nav=fresh();nav["telemetry_age_s"]=age
            self.assertFalse(navigation_is_fresh(nav))
        self.assertFalse(navigation_is_fresh(fresh(), elapsed_s=5))
        self.assertFalse(navigation_is_fresh({}))

    def test_session_identity_and_inactive_snapshot_are_rejected(self):
        nav=fresh();nav["current"]["active"]=False
        self.assertFalse(navigation_is_fresh(nav))
        nav=fresh();nav["session_id"]="previous"
        self.assertFalse(navigation_is_fresh(nav))

    def test_http_delay_counts_toward_same_five_second_budget(self):
        nav=fresh();out=received_navigation(nav, 5)
        self.assertFalse(navigation_is_fresh(out))
        self.assertEqual(nav["telemetry_age_s"], .1)

    def test_inspection_reads_console_age_instead_of_robot_wall_clock(self):
        obj=SimpleNamespace(token="test")
        with patch("sec_inspection.service.get_json",return_value=dict(navigation=fresh(wall_time=0))):
            self.assertTrue(navigation_is_fresh(Inspection.get_nav(obj)))
        bad=fresh();bad["telemetry_age_s"]=None
        with patch("sec_inspection.service.get_json",return_value=dict(navigation=bad)):
            with self.assertRaisesRegex(RuntimeError,"导航状态"):
                Inspection.get_nav(obj)

if __name__ == "__main__":unittest.main()
