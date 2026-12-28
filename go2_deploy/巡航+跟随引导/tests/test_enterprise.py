"""Offline verification of the enterprise packaging and operator interfaces."""
import base64
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

from ops import assets, configure
from sec_console import station_host
from sec_console.storage import ApiError
from sec_console.trajectory_observation import TrajectoryObservation

ROOT = Path(__file__).resolve().parents[1]

class ReleaseTests(unittest.TestCase):
    def test_follower_sources_match_manifest(self):
        folder = ROOT / 'follower'
        names = dict((s[66:],s[:64]) for s in (folder / 'SHA256SUMS').read_text().splitlines())
        self.assertIn('robot/models/yolo26n_fp16.engine', names)
        self.assertIn('robot/trajectory_control.py', names)
        for name, digest in names.items():
            if (folder/name).is_file():
                self.assertEqual(assets.digest(folder/name), digest, name)

    def test_bad_bundle_creates_no_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'jetson'
            with self.assertRaises(ValueError):
                assets.prepare(ROOT/'follower/SHA256SUMS', 'jetson', dest)
            self.assertFalse(dest.exists())

    def test_workstation_setup_is_local_and_repeatable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root/'config').mkdir()
            shutil.copyfile(ROOT/'config/vlm_config.example.yaml',root/'config/vlm_config.example.yaml')
            for role in ('console','inspection','voice'):
                name = f'sec_{role}/config.example.json'
                (root/name).parent.mkdir()
                shutil.copyfile(ROOT/name, root/name)
            link = root/'sec_console/data/link'
            with patch.object(configure,'ROOT',root), patch.object(station_host,'KIT',link), \
                 patch.object(station_host,'HOSTFILE',link/'ssh_config'), patch('subprocess.run') as launch:
                data = configure.configure('172.18.1.20','DEMO01')
                self.assertTrue((root/'config/vlm_config.yaml').is_file())
                self.assertNotIn('api_key', (root/'config/vlm_config.yaml').read_text())
                token = (data/'access_token.json').read_bytes()
                configure.configure('172.18.1.20','DEMO01')
                self.assertEqual(token,(data/'access_token.json').read_bytes())
                self.assertEqual(0,(data/'access_token.json').stat().st_mode & 0o077)
                self.assertEqual(len(list((data/'systemd').glob('*.service'))),7)
                self.assertIn('StrictHostKeyChecking yes',(link/'ssh_config').read_text())
                with self.assertRaises(FileExistsError):
                    configure.configure('172.18.1.21','DEMO01')
                self.assertIn('172.18.1.20',(link/'ssh_config').read_text())
                launch.assert_not_called()

    def test_reject_invalid_unit_parameters(self):
        for root,sn in [('/opt/app','x\nRestart=no'),('/opt/a b','CAMERA'),('/tmp/%i','CAMERA')]:
            with self.assertRaises(ValueError):
                configure.units(Path(root),sn)

    def test_follow_rejects_unconfirmed_motion_and_malformed_sessions(self):
        robot = Mock()
        route = TrajectoryObservation(robot)
        case = dict(track_id=10, session='a'*32, confirmed_clear=True)
        for changes in [dict(confirmed_clear=False),dict(confirmed_clear=1),dict(session='test'),dict(track_id=True)]:
            with self.assertRaises(ApiError):
                route.handle('POST','/api/follow/trial_start',{**case, **changes})
        robot.ssh.assert_not_called()

    def test_follow_forwards_only_supported_fields_to_local_controller(self):
        robot = Mock()
        robot.ssh.return_value = '{}'
        route = TrajectoryObservation(robot)
        body = dict(track_id=7,session='a'*32,confirmed_clear=True)
        route.handle('POST','/api/follow/trial_start',{**body,'speed':2})
        command = robot.ssh.call_args.args[0]
        self.assertIn('/Go2-Follow/robot/trajectory_control.py',command)
        self.assertEqual(json.loads(base64.b64decode(command.split()[-1])),dict(action='trial_start',**body))
