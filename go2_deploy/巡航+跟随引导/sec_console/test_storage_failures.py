"""Fault injection for candidate storage; no production data or robot access."""

from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from .storage import ApiError, Store, atomic
from .test_storage_contract import document, files_under, make_source


class StorageFailureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.source = make_source(root)
        self.store = Store(root / "data")

    def test_replace_failure_preserves_destination_and_removes_temp(self):
        path = self.store.root / "sample.json"
        atomic(path, {"revision": 1})
        before = path.read_bytes()
        with patch.object(Path, "replace", side_effect=OSError("injected replace failure")):
            with self.assertRaises(OSError):
                atomic(path, {"revision": 2})
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(path.parent.glob("sample.json.*.tmp")), [])

    def test_failed_import_is_invisible_and_retryable(self):
        before = files_under(self.source)
        copy_file = shutil.copy2

        def fail_during_copy(source, target):
            if source.name == "occupancy_grid.json":
                raise OSError("injected copy failure")
            return copy_file(source, target)

        with patch("sec_console.persistence.maps.shutil.copy2", side_effect=fail_during_copy):
            with self.assertRaises(OSError):
                self.store.import_saved(self.source, "map_one")
        self.assertEqual(self.store.list(), [])
        self.assertFalse((self.store.maps / "map_one").exists())
        self.assertEqual(list((self.store.root / "imports").iterdir()), [])
        self.assertEqual(files_under(self.source), before)
        self.assertEqual(self.store.import_saved(self.source, "map_one")["id"], "map_one")

    def test_preexisting_incomplete_archive_is_preserved(self):
        directory = self.store.maps / "map_one"
        directory.mkdir()
        marker = directory / "unfinished.txt"
        marker.write_text("existing recovery evidence", encoding="utf-8")
        with self.assertRaises(ApiError) as caught:
            self.store.import_saved(self.source, "map_one")
        self.assertEqual(caught.exception.code, "incomplete_map_archive")
        self.assertEqual(marker.read_text(encoding="utf-8"), "existing recovery evidence")
        self.assertFalse((directory / "manifest.json").exists())

    def test_revision_must_be_integer_without_modifying_archive(self):
        self.store.import_saved(self.source, "map_one")
        before = files_under(self.store.maps)
        for invalid in (False, 0.0):
            body = document()
            body["revision"] = invalid
            with self.subTest(revision=invalid), self.assertRaises(ApiError) as caught:
                self.store.save_waypoints("map_one", body)
            self.assertEqual(caught.exception.code, "revision_conflict")
        self.assertEqual(files_under(self.store.maps), before)


if __name__ == "__main__":
    unittest.main()
