"""Persistent contract tests with two independent temporary map stores."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .storage import Store, atomic
from .resume import resume_info, validate_initial_pose


def make_source(root):
    source = root / "source"
    source.mkdir()
    atomic(source / "occupancy_grid.json", dict(
        w=3, h=2, resolution=.5, origin=[0., 0.], data=[0, 0, 0, 0, -1, 100]))
    atomic(source / "save_report.json", dict(saved_at=1, session="fixture", parent_map_id="parent"))
    (source / "map.pgm").write_bytes(b"P5\n3 2\n255\n" + bytes([254, 205, 0, 254, 254, 254]))
    (source / "map.yaml").write_text("image: map.pgm\n", encoding="utf-8")
    (source / "slam_graph.data").write_bytes(b"test-graph-data")
    (source / "slam_graph.posegraph").write_bytes(b"test-posegraph")
    return source


def document():
    return dict(revision=0, waypoints=[dict(id="wp1", name=" 起点 ", x=.25, y=.25, yaw=7.)],
                route=dict(waypoint_ids=["wp1"], loop=False))


def files_under(root):
    return {str(path.relative_to(root)): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


class StorageContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.source = make_source(root)
        self.stores = [Store(root / "cold"), Store(root / "warm")]
        for store in self.stores:
            store.import_saved(self.source, "map_one", "测试地图")

        self.stores[0] = Store(self.stores[0].root)

    def test_archive_and_waypoint_lifecycle_survives_restart(self):
        original = files_under(self.source)
        results = []
        for store in self.stores:
            values = [store.list(), store.grid("map_one"), store.rename("map_one", " 新名字 ")]
            saved = store.save_waypoints("map_one", document())
            values.extend([saved, store.waypoints("map_one"), store.get("map_one")])
            store.import_saved(self.source, "map_one")
            self.assertEqual(store.waypoints("map_one"), saved)
            values.append(store.delete("map_one", saved["revision"]))
            restarted = type(store)(store.root)
            values.extend([restarted.import_saved(self.source, "map_one"), restarted.list()])
            self.assertEqual(values[6],dict(id="map_one",deleted=True,recoverable=True))
            self.assertIsNone(values[7])
            self.assertEqual(values[8],[])
            self.assertEqual(saved['revision'],1)
            self.assertEqual(saved['waypoints'][0]['name'],'起点')
            results.append((values, files_under(store.root)))
        self.assertEqual(results[0], results[1])
        self.assertEqual(files_under(self.source), original)

    def test_validation_errors_do_not_persist_changes(self):
        original = files_under(self.stores[0].root)
        variants = []
        for revision in (None, 99, "0"):
            body = document(); body["revision"] = revision; variants.append(body)
        for points in (None, [None], [], [document()["waypoints"][0]] * 2):
            body = document(); body["waypoints"] = points; variants.append(body)
        for key, value in (("id", "../escape"), ("name", " "), ("x", float("nan")),
                           ("x", True), ("x", "0"), ("x", -1.), ("y", 10.)):
            body = document(); body["waypoints"][0][key] = value; variants.append(body)
        for x, y in ((.75, .75), (1.25, .75)):
            body = document(); body["waypoints"][0].update(x=x, y=y); variants.append(body)
        for route in (None, dict(waypoint_ids=["missing"], loop=False),
                      dict(waypoint_ids=["wp1", "wp1"], loop=False),
                      dict(waypoint_ids=["wp1"], loop=1)):
            body = document(); body["route"] = route; variants.append(body)
        for body in variants:
            with self.subTest(body=body):
                errors = []
                for store in self.stores:
                    try:
                        store.save_waypoints("map_one", copy.deepcopy(body))
                    except Exception as error:
                        errors.append((getattr(error, "status", None),
                                       getattr(error, "code", None), str(error)))
                    else:
                        self.fail("Invalid document was accepted")
                self.assertEqual(errors[0], errors[1])
                self.assertIn(errors[0][0],(400,409,422))
        self.assertEqual(files_under(self.stores[0].root), original)
        self.assertEqual(files_under(self.stores[0].root), files_under(self.stores[1].root))

    def test_manual_edit_and_resume_contracts(self):
        results = []
        original = files_under(self.source)
        for store in self.stores:
            saved = store.save_waypoints("map_one", document())
            meta = store.get("map_one")
            with patch("sec_console.map_editing.time.time", return_value=123.), \
                    patch("sec_console.map_editing.time.strftime", return_value="fixture"), \
                    patch("sec_console.map_editing.uuid.uuid4", return_value=SimpleNamespace(hex="abcdef012345")):
                edited = store.edit_grid("map_one", dict(
                    name="清理图", base_grid_sha256=meta["grid_sha256"],
                    waypoints_revision=saved["revision"], erase_runs=[[5, 6]], fill_free_runs=[[4, 5]]))
            self.assertEqual(store.grid("map_one")["data"][-2:], [-1, 100])
            self.assertEqual(store.grid(edited["id"])["data"][-2:], [0, 0])
            info = resume_info(store, edited["id"])
            self.assertFalse(info["available"])
            self.assertTrue(resume_info(store, "map_one")["archive_present"])
            pose = validate_initial_pose(store, "map_one", dict(frame="map", x=.25, y=.25, yaw=0.))
            results.append((edited, info, pose, files_under(store.root)))
        self.assertEqual(results[0], results[1])
        self.assertEqual(files_under(self.source), original)


if __name__ == "__main__":
    unittest.main()
