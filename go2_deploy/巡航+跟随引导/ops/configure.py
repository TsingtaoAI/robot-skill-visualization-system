"""Generate workstation files locally. Never log secrets, start units or contact the dog."""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sec_common.config import load_config
from sec_console.connection import address
from sec_console import station_host

def write_once(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f'Unexpected symlink {path}')
    if path.exists():
        if path.read_text(encoding='utf-8') != data:
            raise FileExistsError(f'Review existing file before changing it: {path}')
        return
    with path.open('x', encoding='utf-8') as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(data)

def units(root, serial):
    if not re.fullmatch(r'/[a-zA-Z0-9_./+-]+', str(root)):
        raise ValueError('Use an absolute installation path with simple ASCII characters')
    if not isinstance(serial, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{4,40}', serial):
        raise ValueError('Check the serial number of the D435i')
    cfg = '--config sec_console/config.json'
    entries = {
        'console': f'-m sec_console.app {cfg}',
        'camera': f'-m sec_console.camera_service {cfg}',
        'person': f'-m sec_person.app {cfg} --serial {serial}',
        'voice': '-m sec_voice.service --config sec_voice/config.json',
        'inspection': '-m sec_inspection.service',
        'lidar': f'-m sec_lidar.app {cfg}',
        'temperature': 'telemetry/monitor.py',
    }
    files = {}
    for name, cmd in entries.items():
        after = '' if name == 'console' else 'After=go2-console.service\n'
        files[f'go2-{name}.service'] = (
            f'[Unit]\nDescription=Go2 {name}\nPartOf=go2-workstation.target\n{after}'
            f'\n[Service]\nType=simple\nWorkingDirectory={root}\n'
            f'ExecStart={root}/.venv/bin/python -B {cmd}\n'
            'UMask=0077\nRestart=on-failure\nRestartSec=4\nTimeoutStopSec=25\n')
    files['go2-workstation.target'] = '[Unit]\nDescription=Go2 workstation\nWants=' + ' '.join(files) + '\n'
    return files

def configure(ip, serial):
    files = units(ROOT, serial)
    ip = address(ip)
    data = ROOT / 'sec_console/data'
    vlm = ROOT / 'config/vlm_config.yaml'
    if not vlm.exists():
        write_once(vlm, vlm.with_name('vlm_config.example.yaml').read_text(encoding='utf-8'))
    for role in ('console', 'voice', 'inspection'):
        path = ROOT / ('sec_' + role) / 'config.json'
        template = path.with_name('config.example.json')
        if not path.exists():
            write_once(path, template.read_text(encoding='utf-8'))
        config = load_config(path, role)
        if config.get('bind') != '127.0.0.1' or config['robot']['ssh_host'] != 'sec-go2':
            raise ValueError(f'Review local bind address and SSH alias in {path}')
    token = data / 'access_token.json'
    if not token.exists():
        write_once(token, json.dumps({'token':secrets.token_urlsafe(32)}) + '\n')
    if token.is_symlink() or not json.loads(token.read_text()).get('token'):
        raise ValueError('Invalid console token file')
    alias = station_host.HOSTFILE
    conn = station_host.KIT / 'connection.json'
    if alias.exists() or conn.exists():
        if not alias.is_file() or not conn.is_file() or json.loads(conn.read_text()).get('robot_ip') != ip:
            raise FileExistsError('Existing SSH alias must be reviewed. Use the connection page for address changes.')
    else:
        station_host.set_host(ip)
    for name, contents in files.items():
        write_once(data / 'systemd' / name, contents)
    return data

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', required=True, help='Private Jetson IPv4 address')
    parser.add_argument('--serial', required=True, help='Serial number of the D435i')
    args = parser.parse_args()
    os.umask(0o077)
    directory = configure(args.ip, args.serial)
    print('Prepared',directory / 'systemd')
    print('SSH config directive: Include',directory / 'link/ssh_config')
