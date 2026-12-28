"""Console HTTP contracts against fake robot services and disposable map data.

Only a loopback HTTP server is started. No Robot, SSH, ROS or motion is used.
"""

import gzip
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import zipfile

from sec_console.api.http import make_handler
from sec_console.api.routes import ConsoleApi
from sec_console.storage import Store, atomic


class ConsoleHttpTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.store = Store(root / "data")
        source = root / "saved"
        source.mkdir()
        atomic(
            source / "occupancy_grid.json",
            dict(w=2, h=2, resolution=1.0, origin=[0.0, 0.0], data=[0, 0, 0, 100]),
        )
        atomic(source / "save_report.json", dict(saved_at=1, session="test-only"))
        (source / "map.pgm").write_bytes(b"P5\n2 2\n255\n" + bytes([254, 0, 254, 254]))
        (source / "map.yaml").write_text("image: map.pgm\n")
        self.store.import_saved(source, "map_one", "Test map")
        self.nav = Mock(
            spec=["active", "status", "heartbeat", "move", "stop", "request", "resume", "display_status", "plan_turn"]
        )
        self.nav.active.return_value = False
        self.nav.status.return_value = dict(motion_enabled=False)
        self.nav.current = dict(map_id="map_one")
        for name in ["heartbeat", "move", "stop", "request", "resume", "plan_turn"]:
            getattr(self.nav, name).return_value = dict(ok=True)
        self.robot = SimpleNamespace(
            lock=threading.RLock(),
            snapshot=None,
            current=None,
            navigation=self.nav,
            status=Mock(return_value=dict(state="idle")),
            confirm_resume=Mock(return_value=dict(ok=True)),
        )
        web = root / "web"
        web.mkdir()
        (web / "index.html").write_text("<html>__TOKEN__</html>")
        (web / "app.js").write_text("/* test asset */")
        atomic(root / "api_schema.json", dict(version=1))
        self.api = ConsoleApi(self.store, self.robot, root, web, "test-console-token")
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(self.api, self.store.root)
        )
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs=dict(poll_interval=0.02),
            daemon=True,
        )
        self.thread.start()
        self.addCleanup(self.close_server)

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.assertFalse(self.thread.is_alive())

    def test_display_endpoint_is_authenticated_read_only_and_never_renews_lease(self):
        self.nav.display_status.return_value=dict(available=False)
        code,value,_=self.request('GET','/api/navigation/display',authorized=False)
        self.assertEqual(code,401)
        self.nav.display_status.assert_not_called()
        code,value,headers=self.request('GET','/api/navigation/display')
        self.assertEqual(code,200)
        self.assertEqual(value,dict(available=False))
        self.assertEqual(headers['Cache-Control'],'no-store')
        self.nav.heartbeat.assert_not_called()
        self.nav.move.assert_not_called()
        self.nav.resume.assert_not_called()

    def request(self, method, path, body=None, headers=None, authorized=True):
        fields = {"X-SEC-Token": self.api.token} if authorized else {}
        if isinstance(body, dict):
            body = json.dumps(body).encode()
            fields["Content-Type"] = "application/json"
        if headers:
            fields.update(headers)
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=2)
        try:
            connection.request(method, path, body=body, headers=fields)
            response = connection.getresponse()
            raw = response.read()
            metadata = dict(response.getheaders())
            self.assertEqual(int(metadata["Content-Length"]), len(raw))
            if metadata.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            value = (
                json.loads(raw)
                if metadata["Content-Type"] == "application/json"
                else raw
            )
            return response.status, value, metadata
        finally:
            connection.close()

    def test_auth_and_invalid_bodies_cannot_reach_motion(self):
        cases = [
            (None, {}, False, 401, "unauthorized"),
            ({}, {"Origin": "http://unrelated.example"}, True, 403, "origin_mismatch"),
            (b"{}", {}, True, 415, "json_required"),
            (b"{", {"Content-Type": "application/json"}, True, 400, "invalid_json"),
            (b"[]", {"Content-Type": "application/json"}, True, 400, "object_required"),
            (
                b"{}",
                {"Content-Type": "application/json", "Content-Length": "256001"},
                True,
                413,
                "body_limit",
            ),
        ]
        for body, headers, authorized, expected, code in cases:
            with self.subTest(code=code):
                status, value, _ = self.request(
                    "POST", "/api/navigation/start", body, headers, authorized
                )
                self.assertEqual((status, value["error"]["code"]), (expected, code))
        # A token in the URL is accepted for reads, never for a motion write.
        self.assertEqual(
            self.request(
                "GET", "/api/status?token=" + self.api.token, authorized=False
            )[0],
            200,
        )
        self.assertEqual(
            self.request(
                "POST",
                "/api/navigation/start?token=" + self.api.token,
                {},
                authorized=False,
            )[0],
            401,
        )
        self.nav.move.assert_not_called()
        self.assertEqual(
            self.request("POST", "/api/navigation/start", dict(run_id="test-run"))[0],
            200,
        )
        self.nav.move.assert_called_once_with(dict(run_id="test-run"))

    def test_navigation_and_resume_commands_preserve_payloads(self):
        continuation = dict(session_id="s", run_id="r", pause_id="pause", map_id="map_one", plan_id="p", revision=7)
        self.assertEqual(self.request("POST", "/api/navigation/resume", continuation, authorized=False)[0], 401)
        self.nav.resume.assert_not_called()
        self.assertEqual(self.request("POST", "/api/navigation/resume", continuation,
                         headers={"Origin": "http://unrelated.example"})[0], 403)
        self.nav.resume.assert_not_called()
        self.assertEqual(self.request("POST", "/api/navigation/resume", continuation)[0], 200)
        self.nav.resume.assert_called_once_with(continuation)

        heartbeat = dict(session_id="s", run_id="r", sequence=8)
        self.assertEqual(
            self.request("POST", "/api/navigation/heartbeat", heartbeat)[0], 200
        )
        self.nav.heartbeat.assert_called_once_with(heartbeat)
        self.request("POST", "/api/navigation/stop", {})
        self.nav.stop.assert_called_once_with()
        self.nav.stop.reset_mock()
        self.request("POST", "/api/localization/stop", {})
        self.nav.stop.assert_called_once_with(close=True)
        self.request("POST", "/api/robot/stand", {})
        self.nav.request.assert_called_once_with("stand")
        self.assertEqual(
            self.request(
                "POST", "/api/scan/resume/confirm", dict(session_id="s", generation=3)
            )[0],
            202,
        )
        self.robot.confirm_resume.assert_called_once_with("s", 3)

    def test_reception_turn_plan_requires_auth_and_only_prepares_plan(self):
        body=dict(map_id='map_one',revision=7)
        self.assertEqual(self.request('POST','/api/navigation/turn-plan',body,authorized=False)[0],401)
        self.nav.plan_turn.assert_not_called()
        self.assertEqual(self.request('POST','/api/navigation/turn-plan',body)[0],200)
        self.nav.plan_turn.assert_called_once_with(body)
        self.nav.move.assert_not_called()

    def test_map_guards_and_waypoint_revision_survive_http_boundary(self):
        self.nav.active.return_value = True
        status, value, _ = self.request("DELETE", "/api/maps/map_one", dict(revision=0))
        self.assertEqual((status, value["error"]["code"]), (409, "navigation_active"))
        self.nav.active.return_value = False
        self.robot.current = dict(id="map_one", phase="mapping")
        status, value, _ = self.request("DELETE", "/api/maps/map_one", dict(revision=0))
        self.assertEqual((status, value["error"]["code"]), (409, "scan_active"))
        self.robot.current = None
        self.assertEqual(
            self.request("PATCH", "/api/maps/map_one", dict(name="Renamed"))[0], 200
        )
        self.assertEqual(self.store.get("map_one")["name"], "Renamed")
        document = dict(
            revision=0,
            waypoints=[dict(id="wp_1", name="Goal", x=0.5, y=0.5, yaw=0)],
            route=dict(waypoint_ids=["wp_1"], loop=False),
        )
        self.nav.status.return_value = dict(motion_enabled=True)
        self.assertEqual(
            self.request("PUT", "/api/maps/map_one/waypoints", document)[0], 409
        )
        self.assertEqual(self.store.waypoints("map_one")["revision"], 0)
        self.nav.status.return_value = dict(motion_enabled=False)
        self.assertEqual(
            self.request("PUT", "/api/maps/map_one/waypoints", document)[1]["revision"],
            1,
        )
        self.assertEqual(
            self.request("PUT", "/api/maps/map_one/waypoints", document)[0], 409
        )
        self.assertEqual(self.store.waypoints("map_one")["revision"], 1)

    def test_static_compression_download_and_error_contract(self):
        status, html, headers = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(self.api.token.encode(), html)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(headers["Referrer-Policy"], "no-referrer")
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.robot.status.return_value = dict(message="test" * 1000)
        status, value, headers = self.request(
            "GET", "/api/status", headers={"Accept-Encoding": "gzip"}
        )
        self.assertEqual(headers["Content-Encoding"], "gzip")
        self.assertEqual(value, self.robot.status.return_value)
        (self.store.path("map_one") / "private.txt").write_text("not-exported")
        status, raw, headers = self.request(
            "GET", "/api/maps/map_one/download", headers={"Accept-Encoding": "gzip"}
        )
        self.assertEqual((status, headers["Content-Type"]), (200, "application/zip"))
        self.assertNotIn("Content-Encoding", headers)
        self.assertEqual(
            headers["Content-Disposition"], 'attachment; filename="map_one.zip"'
        )
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            self.assertIn("waypoints.json", archive.namelist())
            self.assertNotIn("private.txt", archive.namelist())
        self.robot.status.side_effect = RuntimeError("test-private-diagnostic")
        status, value, _ = self.request("GET", "/api/status")
        self.assertEqual((status, value["error"]["code"]), (500, "internal_error"))
        self.assertNotIn("test-private-diagnostic", json.dumps(value))
        self.assertIn(
            "test-private-diagnostic", (self.store.root / "errors.log").read_text()
        )
        self.assertEqual(self.request("POST", "/api/navigation/heartbeat", {})[0], 200)
        self.assertEqual(
            self.request("GET", "/missing")[1]["error"]["code"], "not_found"
        )

    def test_slow_status_request_does_not_serialize_heartbeat(self):
        entered, release = threading.Event(), threading.Event()

        def slow_status():
            entered.set()
            release.wait(2)
            return dict(state="idle")

        self.robot.status.side_effect = slow_status
        result = []

        def get_status():
            try:
                result.append(self.request("GET", "/api/status")[0])
            except Exception as error:
                result.append(error)

        worker = threading.Thread(target=get_status)
        worker.start()
        try:
            self.assertTrue(entered.wait(1))
            self.assertEqual(
                self.request("POST", "/api/navigation/heartbeat", dict(sequence=1))[0],
                200,
            )
            self.assertTrue(worker.is_alive())
            self.nav.heartbeat.assert_called_once_with(dict(sequence=1))
        finally:
            release.set()
            worker.join(timeout=3)
        self.assertEqual(result, [200])


if __name__ == "__main__":
    unittest.main()
