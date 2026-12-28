"""Read-only robot telemetry dashboard. No command publishers or robot APIs."""
import base64
import collections
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
LOCK = threading.Lock()
STATE = {'status': '等待 Go2 开机联网', 'sample': None, 'received': None}
HISTORY = collections.deque(maxlen=600)
LOG = logging.getLogger('temperature')

# Uses the installed official SDK solely for subscriptions; exits on closed SSH.
READER = r'''
import json,time,threading
from unitree_sdk2py.core.channel import ChannelFactoryInitialize,ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_,SportModeState_
ChannelFactoryInitialize(0,'eth0')
lock=threading.Lock(); data={}; timestamps={}
def low(m):
    v={'motors':[{'index':i,'temperature':int(x.temperature),'mode':int(x.mode),'lost':int(x.lost)} for i,x in enumerate(m.motor_state[:12])],
       'battery':int(m.bms_state.soc),'imu_temperature':int(m.imu_state.temperature),'battery_status':int(m.bms_state.status)}
    with lock:data.update(v);timestamps['low']=time.monotonic()
def sport(m):
    with lock:data['sport_error_code']=int(m.error_code);data['sport_mode']=int(m.mode);timestamps['sport']=time.monotonic()
subs=[]
for topic,typ,callback in [('rt/lf/lowstate',LowState_,low),('rt/lf/sportmodestate',SportModeState_,sport)]:
    s=ChannelSubscriber(topic,typ);s.Init(callback,10);subs.append(s)
try:
    while True:
        with lock:
            v=dict(data);v['low_age_s']=time.monotonic()-timestamps.get('low',time.monotonic()-999)
            v['sport_age_s']=time.monotonic()-timestamps.get('sport',time.monotonic()-999)
        print(json.dumps({'telemetry':v}),flush=True);time.sleep(1)
except (BrokenPipeError,KeyboardInterrupt):pass
finally:
    for s in subs:s.Close()
'''

def snapshot():
    with LOCK:
        out=dict(STATE);out['history']=list(HISTORY)
    age=None if out['received'] is None else max(0,time.time()-out['received'])
    out['age_s']=age
    out['fresh']=out['status']=='已连接' and age is not None and age<3
    return out

def collect():
    encoded=base64.b64encode(READER.encode()).decode()
    command="python3 -u -c \"import base64;exec(base64.b64decode('"+encoded+"'))\""
    while True:
        with LOCK:STATE['status']='正在连接 Go2（失败后自动重试）'
        process=None
        try:
            process=subprocess.Popen(['ssh','-o','StrictHostKeyChecking=yes',
                '-o','BatchMode=yes','-o','ConnectTimeout=4','-o','ServerAliveInterval=3',
                '-o','ServerAliveCountMax=2','sec-go2',command],stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,text=True,bufsize=1)
            for line in process.stdout:
                try:
                    row=json.loads(line)['telemetry']
                    if row.get('low_age_s',999)>3 or len(row.get('motors',[]))!=12:
                        with LOCK:STATE['status']='SSH 已连通，等待机身状态数据'
                        continue
                    now=time.time()
                    with LOCK:
                        STATE.update(status='已连接',sample=row,received=now)
                        HISTORY.append({'time':now,'temperatures':[m['temperature'] for m in row['motors']]})
                    LOG.info(json.dumps({'time':now,**row},ensure_ascii=False))
                except (ValueError,KeyError,TypeError):continue
        except OSError as exc:
            LOG.warning('connection: %s',type(exc).__name__)
        finally:
            if process is not None:
                if process.poll() is None:process.terminate()
                try:process.wait(timeout=3)
                except subprocess.TimeoutExpired:process.kill();process.wait()
            with LOCK:STATE['status']='Go2 未连接／已断开，5 秒后重试'
        time.sleep(5)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=='/api/state':
            content=json.dumps(snapshot(),ensure_ascii=False).encode();kind='application/json; charset=utf-8'
        elif self.path in ('/','/index.html'):
            content=(ROOT/'index.html').read_bytes();kind='text/html; charset=utf-8'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind)
        self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(content)))
        self.end_headers()
        try:self.wfile.write(content)
        except (BrokenPipeError,ConnectionResetError):pass
    def log_message(self,*args):pass

if __name__=='__main__':
    LOG.setLevel(logging.INFO)
    handler=RotatingFileHandler(ROOT/'temperature.jsonl',maxBytes=5*1024*1024,backupCount=1,encoding='utf-8')
    LOG.addHandler(handler)
    server=ThreadingHTTPServer(('127.0.0.1',8918),Handler)
    threading.Thread(target=collect,daemon=True).start()
    server.serve_forever()
