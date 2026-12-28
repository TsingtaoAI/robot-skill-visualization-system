"""Laptop connection UI adapter. Never publishes robot motion commands.

Address changes run in a separate user service so restarting the console cannot
kill the update. Existing pinned SSH host keys remain authoritative.
"""
import ipaddress
import json
import subprocess
import sys
import time
from pathlib import Path

from .storage import ApiError, atomic
from .transport import python_command

from . import station_host as control
KIT = control.KIT
JOB = KIT / 'connection_job.json'


def read_job():
    try: return json.loads(JOB.read_text())
    except (OSError, ValueError): return {}


def busy():
    j = read_job()
    return j.get('state') == 'running' and time.time()-j.get('updated_at',0) < 120


def address(value):
    try: ip = ipaddress.IPv4Address(value)
    except (ValueError, TypeError): raise ApiError(400,'invalid_ip','请输入 Go2 的局域网 IPv4 地址')
    if not ip.is_private or ip.is_loopback or ip.is_unspecified or ip.is_multicast or ip.is_link_local:
        raise ApiError(400,'invalid_ip','仅支持局域网内的机器狗地址')
    return str(ip)


def configured_ip():
    try:
        return json.loads((KIT/'connection.json').read_text()).get('robot_ip')
    except (OSError,ValueError): return None


def probe(ip):
    code = "from pathlib import Path;import json,socket;p=Path('/usr/local/bin/mt7612-wifi-boot.sh');assert Path('/home/unitree/nav_thesis_sec/slam2d_ws').is_dir();print(json.dumps(dict(hostname=socket.gethostname(),hotspot_first=p.is_file() and 'SEC_HOTSPOT_FIRST_V1' in p.read_text())))"
    p = subprocess.run(['ssh','-S','none','-o','ControlMaster=no','-o','BatchMode=yes',
        '-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=4','-o','HostName='+ip,
        'sec-go2',python_command(code)],capture_output=True,text=True,timeout=7)
    if p.returncode:
        raise RuntimeError('无法连接或未通过 Go2 身份校验。请检查同一热点、IP 和机载电脑是否启动；未修改地址。')
    return json.loads(p.stdout)


def assert_idle(status):
    n = status.get('navigation') or {}
    current = status.get('current') or {}
    if n.get('motion_enabled') or (n.get('current') or {}).get('active'):
        raise ApiError(409,'navigation_active','请先停止任务并结束定位，再更换连接地址')
    if current.get('phase') in {'starting','mapping','stopping','saving','localizing','awaiting_confirmation','resuming'}:
        raise ApiError(409,'mapping_active','请先停止并保存扫图，再更换连接地址')
    if (status.get('operation') or {}).get('state') in {'running','pending'}:
        raise ApiError(409,'operation_active','有操作正在执行，请完成后再更换地址')


class ConnectionService:
    def __init__(self, robot): self.robot = robot

    def status(self):
        return dict(supported=(KIT/'ssh_config').is_file() and self.robot.host=='sec-go2',
                    robot_ip=configured_ip(), connected=self.robot.connected,
                    connection_error=self.robot.connection_error,
                    hotspot='Go2', job=read_job(), busy=busy())

    def start(self, body):
        action = body.get('action','check')
        if action not in ('check','apply'):raise ApiError(400,'invalid_action','未知连接操作')
        if not self.status()['supported']:raise ApiError(409,'unsupported','此入口用于已配置的本机 Ubuntu 环境')
        ip = address(body.get('address') or configured_ip())
        with self.robot.lock:
            if busy():raise ApiError(409,'connection_busy','连接检测或更新正在执行')
            if action=='apply':assert_idle(self.robot.status())
            atomic(JOB,dict(state='running',action=action,address=ip,updated_at=time.time(),message='正在验证 Go2 连接'))
            p = subprocess.run(['systemd-run','--user','--quiet','--collect',
                '--unit=sec-connection-job','--property=RuntimeMaxSec=90',
                '--working-directory='+str(self.robot.base.parent),sys.executable,
                '-B','-m','sec_console.connection',action,ip],capture_output=True,text=True,timeout=5)
            if p.returncode:
                atomic(JOB,dict(state='failed',updated_at=time.time(),message='无法启动连接检测，请稍后重试'))
                raise ApiError(503,'job_failed','连接检测未能启动；地址未修改')
        return self.status()


def job(action, ip):
    def report(state, message, **extra):
        atomic(JOB,dict(state=state,action=action,address=ip,updated_at=time.time(),message=message,**extra))
    try:
        details=probe(ip)
        if action=='check' or ip==configured_ip():
            report('succeeded','Go2 已连通并通过已登记的 SSH 身份校验',**details)
            return
        assert_idle(control.api('/api/status'))
        original_host=control.HOSTFILE.read_bytes()
        connection_path=KIT/'connection.json'
        original_connection=connection_path.read_bytes() if connection_path.exists() else None
        report('running','Go2 身份已确认，正在切换本机连接；控制台将短暂重连',**details)
        try:
            control.stop()
            control.set_host(ip)
            control.start()
        except Exception:
            # Restore only laptop connection settings. Never switch robot Wi-Fi.
            subprocess.run(['systemctl','--user','stop',control.TARGET],timeout=20,check=True)
            control.HOSTFILE.write_bytes(original_host)
            if original_connection is not None:connection_path.write_bytes(original_connection)
            subprocess.run(['systemctl','--user','start',control.TARGET],timeout=20,check=True)
            raise RuntimeError('连接更新未完成，已恢复原地址；请检查热点和 Go2 是否在线') from None
        report('succeeded','连接地址已更新，本机服务已恢复；未启动定位或行走',**details)
    except Exception as exc:
        report('failed',str(exc)[:350])


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1] not in ('check','apply'):raise SystemExit(2)
    job(sys.argv[1],address(sys.argv[2]))
