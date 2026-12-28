"""Destructive operations use disposable fixtures; no robot or real photos."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from .library import ObservationLibrary, delete_record
from .records import ObservationRecords
from .service import Inspection


class LibraryChecks(unittest.TestCase):
    def record(self, root, number, started=0, status="completed"):
        identifier = "obs_" + format(number, "020x")
        folder = Path(root) / identifier
        folder.mkdir()
        (folder / "view_00.jpg").write_bytes(b"test image")
        doc = dict(id=identifier, started_at=started, status=status,
                   waypoint=dict(name="航点 " + str(number)),
                   photos=[dict(file="view_00.jpg")])
        (folder / "manifest.json").write_text(json.dumps(doc))
        return identifier, folder

    def service(self, root):
        worker = Inspection.__new__(Inspection)
        worker.runs = Path(root)
        worker.records = ObservationRecords(root)
        worker.lock = threading.RLock()
        worker.busy_ids = set()
        worker.nav = {}
        worker.get_nav = Mock(side_effect=OSError("console offline"))
        worker.audit = Mock()
        return worker

    def test_pagination_uses_capture_time_not_modification_time(self):
        with tempfile.TemporaryDirectory() as root:
            for n in range(15):
                self.record(root, n, started=n)
            library = ObservationLibrary(root)
            result = library.page()
            self.assertEqual((result["total"], result["pages"]), (15, 2))
            self.assertEqual(result["items"][0]["started_at"], 14)
            old = Path(root) / ("obs_" + "0" * 20) / "manifest.json"
            old.write_text(old.read_text() + " ")
            library.invalidate()
            self.assertEqual(library.page()["items"][0]["started_at"], 14)
            self.assertEqual(len(library.page({"page":2})["items"]), 3)
            self.assertEqual(library.page({"q":"航点 14"})["total"], 1)

    def test_record_delete_removes_images_and_manifest_without_backup(self):
        with tempfile.TemporaryDirectory() as root:
            identifier, folder = self.record(root, 1)
            result = delete_record(root, identifier)
            self.assertEqual(result["deleted_photos"], 1)
            self.assertFalse(folder.exists())
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_unknown_files_and_symlinks_are_not_removed(self):
        with tempfile.TemporaryDirectory() as root:
            identifier, folder = self.record(root, 1)
            extra = folder / "notes.txt"
            extra.write_text("preserve")
            with self.assertRaises(ValueError):
                delete_record(root, identifier)
            self.assertTrue((folder / "view_00.jpg").exists())
            extra.unlink()
            (folder / "view_00.jpg").unlink()
            target = Path(root) / "outside.jpg"
            target.write_bytes(b"preserve")
            (folder / "view_00.jpg").symlink_to(target)
            with self.assertRaises(ValueError):
                delete_record(root, identifier)
            self.assertEqual(target.read_bytes(), b"preserve")
            with self.assertRaises(ValueError):
                delete_record(root, "../outside")

    def test_offline_batch_deletes_only_terminal_nonbusy_records(self):
        with tempfile.TemporaryDirectory() as root:
            done, gone = self.record(root, 1)
            active, active_path = self.record(root, 2, status="capturing")
            busy, busy_path = self.record(root, 3)
            worker = self.service(root)
            worker.busy_ids.add(busy)
            result = worker.delete_batch(dict(ids=[done, active, busy], permanent=True), records=True)
            self.assertEqual([v["id"] for v in result["deleted"]], [done])
            self.assertEqual(len(result["failed"]), 2)
            self.assertFalse(gone.exists())
            self.assertTrue(active_path.exists())
            self.assertTrue(busy_path.exists())

    def test_empty_records_can_be_removed_and_photo_delete_keeps_record(self):
        with tempfile.TemporaryDirectory() as root:
            identifier, folder = self.record(root, 1)
            worker = self.service(root)
            result = worker.delete_photo_request(dict(id=identifier, files=["view_00.jpg"], permanent=True))
            self.assertEqual(result["remaining"], 0)
            page = worker.list_records({"status":"empty"})
            self.assertEqual(page["total"], 1)
            result = worker.delete_batch(dict(ids=[identifier], permanent=True), records=True)
            self.assertFalse(result["failed"])
            self.assertFalse(folder.exists())

    def test_batch_confirmation_and_duplicates_rejected_before_deletion(self):
        with tempfile.TemporaryDirectory() as root:
            identifier, folder = self.record(root, 1)
            worker = self.service(root)
            for body in [dict(ids=[identifier], permanent=False),
                         dict(ids=[identifier, identifier], permanent=True)]:
                with self.assertRaises(ValueError):
                    worker.delete_batch(body, records=True)
                self.assertTrue((folder / "view_00.jpg").exists())

    def test_record_deleted_while_speech_history_is_loading_is_not_recreated(self):
        with tempfile.TemporaryDirectory() as root:
            identifier, folder = self.record(root, 1)
            manifest = folder / "manifest.json"
            document = json.loads(manifest.read_text())
            document["speech"] = dict(id="speech-one", status="queued")
            manifest.write_text(json.dumps(document))
            worker = self.service(root)
            worker.voice_url, worker.token = "http://fixture", "fixture"

            def history(*args):
                worker.records.delete_record(identifier)
                return dict(history=[dict(id="speech-one", status="played")])

            with patch("sec_inspection.service.get_json", side_effect=history):
                worker.refresh_speech_records()
            self.assertFalse(folder.exists())


if __name__ == "__main__":
    unittest.main()
