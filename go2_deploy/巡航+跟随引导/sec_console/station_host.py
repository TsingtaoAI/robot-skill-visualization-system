"""Private workstation alias configuration. Never writes into a user's SSH config."""
from pathlib import Path
import ipaddress
import json
import os
import subprocess
import urllib.request

KIT=Path(__file__).resolve().parent/'data/link'
HOSTFILE=KIT/'ssh_config'
TARGET='go2-workstation.target'

def write(path,text):
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    tmp=path.with_suffix('.new')
    with tmp.open('x',encoding='utf-8') as f:
        os.fchmod(f.fileno(),0o600)
        f.write(text)
    tmp.replace(path)

def set_host(ip):
    addr=ipaddress.IPv4Address(ip)
    if not addr.is_private or addr.is_loopback or addr.is_unspecified or addr.is_multicast or addr.is_link_local:
        raise ValueError('Use a private LAN address')
    write(HOSTFILE, f'Host sec-go2\n    HostName {addr}\n    User unitree\n    HostKeyAlias sec-go2\n    StrictHostKeyChecking yes\n    BatchMode yes\nHost *\n')
    write(KIT/'connection.json',json.dumps(dict(robot_ip=str(addr)))+'\n')

def api(route):
    if route!='/api/status':
        raise ValueError(route)
    token=json.loads((KIT.parent/'access_token.json').read_text())['token']
    req=urllib.request.Request('http://127.0.0.1:8902'+route,headers={'X-SEC-Token':token})
    with urllib.request.urlopen(req,timeout=5) as r:
        return json.load(r)

def stop():
    subprocess.run(['systemctl','--user','stop',TARGET],timeout=30,check=True)
def start():
    subprocess.run(['systemctl','--user','start',TARGET],timeout=30,check=True)

