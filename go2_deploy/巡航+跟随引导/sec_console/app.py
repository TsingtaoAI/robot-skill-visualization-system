"""Assemble the SEC console and retain its existing command-line entry point."""

import argparse
import json
import secrets
from http.server import ThreadingHTTPServer
from pathlib import Path

from sec_common.config import load_config
from .api.http import make_handler
from .api.routes import CAPABILITIES, ConsoleApi
from .robot import Robot
from .storage import Store, atomic
from .runtime_logs import RuntimeLogs
from .connection import ConnectionService
from .trajectory_observation import TrajectoryObservation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    config_path = Path(a.config).resolve()
    base = config_path.parent
    config = load_config(config_path, "console")
    data = (base / config.get("data_dir", "data")).resolve()
    store = Store(data)
    token_path = data / "access_token.json"
    if not token_path.exists():
        atomic(token_path, dict(token=secrets.token_urlsafe(32)))
    token = json.loads(token_path.read_text())["token"]
    for relative in config.get("import_dirs", []):
        for d in (base / relative).resolve().glob("*/saved_map"):
            if (d / "occupancy_grid.json").is_file() and (
                d / "save_report.json"
            ).is_file():
                store.import_saved(
                    d,
                    d.parent.name,
                    "首次实机地图 · " + d.parent.name.removeprefix("s_"),
                )
    robot = Robot(config, store, base, autostart=False)
    logs = RuntimeLogs(robot)
    trajectory = TrajectoryObservation(robot)
    server = None
    try:
        robot.start_workers()
        logs.start()
        web = Path(__file__).resolve().parent / "web"
        port = int(config.get("port", 8902))
        atomic(
            data / "server.json",
            dict(
                port=port,
                url="http://"
                + config.get("public_host", "127.0.0.1")
                + ":"
                + str(port)
                + "/?token="
                + token,
            ),
        )
        Handler = make_handler(ConsoleApi(store, robot, base, web, token, logs, ConnectionService(robot), trajectory=trajectory), data)
        server = ThreadingHTTPServer((config.get("bind", "0.0.0.0"), port), Handler)
        print("SEC_CONSOLE_READY", port, flush=True)
        server.serve_forever()
    finally:
        trajectory.close()
        logs.close()
        robot.close()
        if server is not None:
            server.server_close()


if __name__ == "__main__":
    main()
