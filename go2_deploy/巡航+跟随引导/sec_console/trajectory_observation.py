"""Main-console adapter for robot-local RGB-D observation and bounded trials."""
import base64,json,os,select,shlex,struct,subprocess,threading,time
from pathlib import Path
from .storage import ApiError

class TrajectoryObservation:
    def __init__(self,robot):
        self.robot=robot;self.lock=threading.Lock();self.pipe=None;self.udp_pipe=None;self.udp_host=None

    @staticmethod
    def _close(pipe):
        if pipe:
            if pipe.poll() is None:
                pipe.terminate()
                try:pipe.wait(timeout=2)
                except subprocess.TimeoutExpired:pipe.kill();pipe.wait(timeout=2)
            for stream in (pipe.stdin,pipe.stdout):
                if stream:stream.close()

    def close(self):
        self._close(self.pipe);self._close(self.udp_pipe);self.pipe=self.udp_pipe=None

    def _read(self,count,deadline,pipe=None):
        pipe=pipe or self.pipe
        data=bytearray()
        while len(data)<count:
            left=deadline-time.monotonic()
            if left<=0 or not select.select([pipe.stdout],[],[],left)[0]:raise TimeoutError('相机预览传输超时')
            part=os.read(pipe.stdout.fileno(),count-len(data))
            if not part:raise ConnectionError('机载预览连接已关闭')
            data.extend(part)
        return bytes(data)

    def _ssh_preview(self):
        began=time.monotonic()
        try:
            opening=self.pipe is None or self.pipe.poll() is not None
            if opening:
                self._close(self.pipe);self.pipe=None;transport=self.robot.transport
                # A persistent, dedicated TCP connection avoids head-of-line blocking
                # behind navigation/log/camera traffic on the shared SSH master.
                self.pipe=subprocess.Popen(['ssh','-T','-o','ControlMaster=no','-o','ControlPath=none','-o','Compression=no',
                    '-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ServerAliveInterval=3','-o','ServerAliveCountMax=2',transport.host,
                    '/usr/bin/python3 /home/unitree/Go2-Follow/robot/trajectory_control.py --pull'],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
            # Initial SSH authentication takes several seconds on this network;
            # steady-state image requests use the already-open pipe.
            self.pipe.stdin.write(b'next\n');deadline=began+(12 if opening else 3)
            count=struct.unpack('<I',self._read(4,deadline))[0]
            if not 4<count<2_000_000:raise ValueError('无效预览包长度')
            raw=self._read(count,deadline);size=struct.unpack('<I',raw[:4])[0]
            if size>count-4:raise ValueError('不完整预览包')
            state=json.loads(raw[4:4+size]);state['preview_transport_ms']=(time.monotonic()-began)*1000
            encoded=json.dumps(state,ensure_ascii=False).encode()
            return struct.pack('<I',len(encoded))+encoded+raw[4+size:]
        except Exception:
            self._close(self.pipe);self.pipe=None;raise

    def preview(self):
        root=Path(__file__).resolve().parent;key=root/'data/follow_preview.key'
        if not key.exists():return self._ssh_preview()
        began=time.monotonic();state=None;raw=None
        try:
            if self.udp_pipe is None or self.udp_pipe.poll() is not None:
                self._close(self.udp_pipe)
                cfg=subprocess.check_output(['ssh','-G',self.robot.transport.host],text=True,stderr=subprocess.DEVNULL,timeout=3)
                self.udp_host=next(line.split(' ',1)[1] for line in cfg.splitlines() if line.startswith('hostname '))
                self.udp_pipe=subprocess.Popen(['/usr/bin/python3',str(root/'udp_preview_client.py'),'--host',self.udp_host,'--key',str(key)],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
            self.udp_pipe.stdin.write(b'next\n');deadline=time.monotonic()+1.5
            count=struct.unpack('<I',self._read(4,deadline,self.udp_pipe))[0]
            if not 4<count<300000:raise ValueError('Invalid UDP preview size')
            raw=self._read(count,deadline,self.udp_pipe);n=struct.unpack('<I',raw[:4])[0]
            if n>count-4:raise ValueError('Incomplete UDP preview')
            state=json.loads(raw[4:4+n])
        except Exception:
            self._close(self.udp_pipe);self.udp_pipe=None
        if not state or state.get('udp_unavailable'):
            # When idle/loading/offline obtain status, not a delayed TCP image.
            encoded=base64.b64encode(b'{"action":"status"}').decode()
            state=json.loads(self.robot.ssh('/usr/bin/python3 /home/unitree/Go2-Follow/robot/trajectory_control.py --request '+encoded,timeout=10))
            state['preview_channel']='waiting_udp';jpg=b''
        else:jpg=raw[4+n:]
        state['preview_transport_ms']=(time.monotonic()-began)*1000
        encoded=json.dumps(state,ensure_ascii=False,separators=(',',':')).encode()
        return struct.pack('<I',len(encoded))+encoded+jpg

    def handle(self,method,path,body):
        action=path.removeprefix('/api/follow/')
        if (method,action) not in {('GET','preview'),('GET','status'),('POST','start'),('POST','stop'),
                                   ('POST','select'),('POST','clear'),('POST','trial_start'),('POST','trial_stop')}:
            raise ApiError(404,'follow_route_unavailable','不支持此人物跟随操作')
        request=dict(action=action)
        if action in ('stop','select','clear','trial_start','trial_stop'):
            sid=(body or {}).get('session')
            if not isinstance(sid,str) or len(sid)!=32 or any(c not in '0123456789abcdef' for c in sid):
                raise ApiError(400,'invalid_follow_session','无效观察会话，请刷新页面')
            request['session']=sid
        if action in ('select','trial_start'):
            tid=(body or {}).get('track_id')
            if type(tid) is not int or tid<0:raise ApiError(400,'invalid_track','无效人物编号')
            request['track_id']=tid
        if action == 'trial_start':
            if (body or {}).get('confirmed_clear') is not True:
                raise ApiError(400,'trial_confirmation_required','请在现场确认试走区域')
            request['confirmed_clear'] = True
        encoded=base64.b64encode(json.dumps(request).encode()).decode()
        command='/usr/bin/python3 /home/unitree/Go2-Follow/robot/trajectory_control.py --request '+shlex.quote(encoded)
        try:
            # One bounded pull at a time; no video queue, new tunnel or model here.
            if action == 'preview':
                with self.lock:
                    raw = self.preview()
            else:
                # A stop must not wait for the preview transport's SSH fallback.
                raw = self.robot.ssh(command,timeout=15)
        except Exception as exc:raise ApiError(503,'follow_unavailable',str(exc)[-240:]) from exc
        if action=='preview':return 200,raw,'application/octet-stream'
        return 200,json.loads(raw),'application/json'
