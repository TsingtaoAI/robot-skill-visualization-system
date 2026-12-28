"""One bounded, read-only SSH pull channel, independent of motion/telemetry."""
import os
import select
import shlex
import struct
import subprocess
import threading
import time
from .protocol import MAX_META, MAX_BODY, SOURCES, decode, validate


class LidarTransport:
    def __init__(self, robot, source='raw'):
        if source not in SOURCES:raise ValueError('Unsupported lidar source')
        self.source=source
        dds='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="eth0"/></Interfaces></General></Domain></CycloneDDS>'
        command=('source /opt/ros/foxy/setup.bash && '
                 'source /home/unitree/cyclonedds_ws/install/local_setup.bash && '
                 'export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp '
                 'PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
                 'CYCLONEDDS_URI='+shlex.quote(dds)+' && cd '+shlex.quote(robot['remote_root'])+
                 ' && exec python3 -B -m sec_lidar.source --source '+shlex.quote(source))
        self.argv=['ssh','-C','-T','-S','none','-o','ControlMaster=no','-o','BatchMode=yes',
                   '-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=4',
                   '-o','ServerAliveInterval=2','-o','ServerAliveCountMax=2',
                   robot['ssh_host'],'bash -c '+shlex.quote(command)]
        self.process=None
        self.stderr_thread=None
        self.error=''
        self.request_id=0
        self.after=-1
        self.stream_id=None
        self.boot_id=None
        self.last_stamp=None
        self.lock=threading.Lock()

    def start(self):
        self.process=subprocess.Popen(self.argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE,bufsize=0)
        self.stderr_thread=threading.Thread(target=self._stderr,args=(self.process,),daemon=True)
        self.stderr_thread.start()

    def _stderr(self, process):
        try:
            while True:
                line=process.stderr.readline(512)
                if not line:break
                self.error=line.decode('utf8',errors='replace').strip()[-250:]
        except (OSError,ValueError):pass

    @staticmethod
    def _read(stream, size, deadline):
        data=bytearray()
        while len(data)<size:
            left=deadline-time.monotonic()
            if left<=0 or not select.select([stream],[],[],left)[0]:
                raise TimeoutError('雷达数据响应超时')
            chunk=os.read(stream.fileno(),min(65536,size-len(data)))
            if not chunk:raise EOFError('雷达采集已退出')
            data.extend(chunk)
        return bytes(data)

    def pull(self):
        import json
        process=self.process
        if process is None:raise EOFError('雷达连接已关闭')
        began=time.monotonic()
        deadline=began+(8 if self.request_id==0 else 2.5)
        self.request_id+=1
        request=json.dumps(dict(request_id=self.request_id,after=self.after)).encode()+b'\n'
        if not select.select([],[process.stdin],[],max(0,deadline-time.monotonic()))[1]:
            raise TimeoutError('雷达请求写入超时')
        process.stdin.write(request)
        process.stdin.flush()
        a,b=struct.unpack('<II',self._read(process.stdout,8,deadline))
        if not 1<=a<=MAX_META or b>MAX_BODY:raise ValueError('雷达包长度异常')
        meta,body=decode(self._read(process.stdout,a,deadline),self._read(process.stdout,b,deadline))
        validate(meta,body,request_id=self.request_id,after=self.after,
                 stream_id=self.stream_id,boot_id=self.boot_id)
        if any(meta[key]!=value for key,value in SOURCES[self.source].items()):
            raise ValueError('雷达源与配置不一致')
        if meta['kind']=='frame':
            if self.last_stamp is not None and meta['stamp']<=self.last_stamp:
                raise ValueError('雷达源时间不再前进')
            self.after=meta['seq']
            self.stream_id=meta['stream_id']
            self.boot_id=meta['boot_id']
            self.last_stamp=meta['stamp']
        return meta,body,time.monotonic()-began

    def close(self):
        with self.lock:
            process,self.process=self.process,None
        if process is None:return
        try:process.stdin.close()
        except (OSError,ValueError):pass
        try:process.wait(timeout=.6)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:process.wait(timeout=1)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=1)
        if self.stderr_thread:self.stderr_thread.join(timeout=.5)
        for stream in (process.stdout,process.stderr):
            if stream and (stream is not process.stderr or self.stderr_thread is None or not self.stderr_thread.is_alive()):
                stream.close()
