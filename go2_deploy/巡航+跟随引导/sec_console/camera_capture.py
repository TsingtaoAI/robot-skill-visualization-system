"""Read-only camera adapters sharing the existing protocol 2 latest-frame slot.

SDK JPEG remains the default. The optional official UDP receiver never selects
motion modes, enables vendor services, or silently falls back to another source.
"""
import argparse, fcntl, json, re, signal, struct, subprocess, sys, threading, time
from pathlib import Path

def read_exact(pipe,n):
    chunks=[]
    while n:
        b=pipe.read(n)
        if not b: raise EOFError('camera source ended')
        chunks.append(b); n-=len(b)
    return b''.join(chunks)


def backend_settings(value=None):
    """Validate before opening a source; interface is also used in Gst syntax."""
    if value is None:value={}
    if not isinstance(value,dict):raise ValueError('camera settings must be an object')
    backend=value.get('backend','sdk_snapshot')
    interface=value.get('interface','eth0')
    if backend not in ('sdk_snapshot','unitree_udp'):
        raise ValueError('unsupported camera backend')
    if not isinstance(interface,str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,15}',interface):
        raise ValueError('invalid camera interface')
    return backend,interface


class LatestFrame:
    backend='sdk_snapshot'
    age_origin='sdk_receipt'
    pixel_format='jpeg'

    def __init__(self):
        self.cv=threading.Condition();self.latest=None;self.sequence=0;self.error=None

    def put(self, data, received=None):
        with self.cv:
            self.sequence+=1
            self.latest=(self.sequence,time.monotonic() if received is None else received,data)
            self.cv.notify_all()

    def fail(self, error):
        with self.cv:self.error=str(error);self.latest=None;self.cv.notify_all()

    def drain(self, pipe):
        try:
            while True:
                n=struct.unpack('<I',read_exact(pipe,4))[0]
                if not 32<=n<=8000000:raise ValueError('invalid camera payload')
                self.put(read_exact(pipe,n))
        except (OSError,EOFError,ValueError) as exc:
            self.fail(exc)

    def get(self, after, timeout=1.2):
        until=time.monotonic()+timeout
        with self.cv:
            while not self.error:
                if self.latest and self.latest[0]>after and time.monotonic()-self.latest[1]<.5:
                    return self.latest
                remaining=until-time.monotonic()
                if remaining<=0:return None
                self.cv.wait(remaining)
            raise EOFError(self.error)


def udp_pipeline(interface):
    backend_settings({'backend':'unitree_udp','interface':interface})
    # Timestamp at reception and bound reordering/decoded-frame queues. RTP
    # timestamps are NOT camera exposure timestamps or another host's clock.
    return ('udpsrc address=230.1.1.1 port=1720 multicast-iface='+interface+
            ' do-timestamp=true buffer-size=262144 ! '
            'application/x-rtp,media=video,encoding-name=H264,clock-rate=90000 ! '
            'rtpjitterbuffer latency=100 drop-on-latency=true ! '
            'rtph264depay ! h264parse ! avdec_h264 max-threads=2 ! videoconvert ! '
            'video/x-raw,width=1280,height=720,format=BGR ! '
            'queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ! '
            'appsink name=frames max-buffers=1 drop=true sync=false wait-on-eos=false')


def receiver_age_ns(pts, running_time, clock_none):
    """Reject unknown/old timestamps instead of restamping queued video as new."""
    if pts==clock_none or running_time is None or pts<0 or running_time<0:
        return None
    delta=running_time-pts
    # Small future PTS is possible with receiver jitter scheduling. A different
    # clock epoch cannot establish freshness and must not become age zero.
    if delta < -200000000 or delta >= 500000000:return None
    return max(0,delta)


class UnitreeUdpSource(LatestFrame):
    backend='unitree_udp'
    age_origin='gst_receiver_running_time'
    pixel_format='bgr'

    def __init__(self, interface, gst=None):
        super().__init__()
        if gst is None:
            import gi
            gi.require_version('Gst','1.0')
            from gi.repository import Gst
            gst=Gst
        self.gst=gst
        gst.init(None)
        self.pipeline=gst.parse_launch(udp_pipeline(interface))
        self.sink=self.pipeline.get_by_name('frames')
        self.bus=self.pipeline.get_bus()
        self.closed=threading.Event()
        self.thread=None
        self.last_pts=None

    def start(self, numpy):
        self.numpy=numpy
        if self.pipeline.set_state(self.gst.State.PLAYING)==self.gst.StateChangeReturn.FAILURE:
            self.close()
            raise RuntimeError('official UDP receiver failed to start')
        self.thread=threading.Thread(target=self.drain_udp,name='sec-camera-udp',daemon=True)
        self.thread.start()

    def accept_sample(self, sample):
        gst=self.gst
        buffer=sample.get_buffer()
        segment=sample.get_segment()
        pts=(segment.to_running_time(gst.Format.TIME,buffer.pts)
             if segment is not None and buffer.pts!=gst.CLOCK_TIME_NONE else gst.CLOCK_TIME_NONE)
        clock=self.pipeline.get_clock()
        base=self.pipeline.get_base_time()
        running=clock.get_time()-base if clock and base!=gst.CLOCK_TIME_NONE else None
        age_ns=receiver_age_ns(pts,running,gst.CLOCK_TIME_NONE)
        if age_ns is None:return
        if self.last_pts is not None and pts<=self.last_pts:return
        received=time.monotonic()-age_ns/1e9
        caps=sample.get_caps().get_structure(0)
        if (caps.get_value('width'),caps.get_value('height'),caps.get_value('format'))!=(1280,720,'BGR'):
            raise ValueError('unexpected official video format')
        ok,mapped=buffer.map(gst.MapFlags.READ)
        if not ok:raise ValueError('cannot map official video frame')
        try:
            # Fixed 1280px BGR has a 3840-byte aligned row. Reject additional
            # padding instead of guessing stride or returning a corrupt image.
            if len(mapped.data)!=1280*720*3:raise ValueError('unexpected official video stride')
            frame=self.numpy.frombuffer(mapped.data,dtype=self.numpy.uint8).reshape(720,1280,3).copy()
        finally:buffer.unmap(mapped)
        self.put(frame,received=received)
        self.last_pts=pts

    def drain_udp(self):
        gst=self.gst
        try:
            while not self.closed.is_set():
                message=self.bus.pop_filtered(gst.MessageType.ERROR|gst.MessageType.EOS)
                if message is not None:raise EOFError('official UDP decoder ended or failed')
                sample=self.sink.emit('try-pull-sample',100000000)
                if sample is not None:self.accept_sample(sample)
        except Exception as exc:
            self.fail(exc)

    def close(self):
        self.closed.set()
        # try-pull-sample is bounded, so no network packet is needed to stop.
        if self.thread:self.thread.join(timeout=.5)
        self.pipeline.set_state(self.gst.State.NULL)
        if self.thread:self.thread.join(timeout=1)
        self.fail('official UDP receiver closed')


def pull_reply(source, request, encode):
    """One request yields one latest image; timestamps never cross host clocks."""
    began=time.monotonic()
    request_id=request['request_id'];after=request.get('after',-1)
    width=request.get('width',640);quality=request.get('quality',55)
    if type(request_id) is not int or type(after) is not int or width not in (640,960) or quality not in (55,75):
        raise ValueError('invalid preview request')
    item=source.get(after)
    meta=dict(protocol=2,request_id=request_id,width=width,quality=quality,
              age_origin=source.age_origin,backend=source.backend,sequence=after)
    if item is None:return dict(meta,error='waiting_camera'),b''
    seq,received,data=item
    payload=encode(data,width,quality)
    ready=time.monotonic()
    return dict(meta,sequence=seq,source_age_s=max(0.,ready-received),
                response_time_s=max(0.,ready-began)),payload

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pull-preview',action='store_true',required=True)
    parser.add_argument('--backend',default='sdk_snapshot')
    parser.add_argument('--interface',default='eth0')
    args=parser.parse_args()
    backend,interface=backend_settings(vars(args))
    root=Path(__file__).resolve().parent
    lock=open(root/'capture.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def stop(*args): raise SystemExit(0)
    for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT): signal.signal(sig,stop)
    proc=None;drain=None;latest=None
    try:
        if backend=='sdk_snapshot':
            # Start SDK child before OpenCV changes library paths in Python.
            proc=subprocess.Popen([str(root/'camera_sample'),interface],stdout=subprocess.PIPE,stderr=sys.stderr,bufsize=0)
            latest=LatestFrame()
        else:
            latest=UnitreeUdpSource(interface)
        import cv2
        import numpy as np
        cv2.setNumThreads(1)
        def encode(data,width,quality):
            a=(cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
               if latest.pixel_format=='jpeg' else data)
            if a is None:raise ValueError('invalid source image')
            h,w=a.shape[:2]
            if w>width:a=cv2.resize(a,(width,round(h*width/w)),interpolation=cv2.INTER_AREA)
            ok,jpg=cv2.imencode('.jpg',a,[cv2.IMWRITE_JPEG_QUALITY,quality])
            if not ok:raise ValueError('JPEG encoding failed')
            return jpg.tobytes()
        if backend=='sdk_snapshot':
            drain=threading.Thread(target=latest.drain,args=(proc.stdout,),daemon=True)
            drain.start()
        else:latest.start(np)
        while True:
            line=sys.stdin.buffer.readline(8193)
            if not line:break
            if len(line)>8192:raise ValueError('preview request too large')
            meta,payload=pull_reply(latest,json.loads(line),encode)
            header=json.dumps(meta,separators=(',',':')).encode()
            sys.stdout.buffer.write(struct.pack('<II',len(header),len(payload))+header+payload)
            sys.stdout.buffer.flush()
    except (BrokenPipeError,EOFError): pass
    finally:
        if backend=='unitree_udp' and latest is not None:latest.close()
        if proc is not None:
            proc.terminate()
            try: proc.wait(timeout=3)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            if drain:drain.join(timeout=1)
            proc.stdout.close()
        lock.close()

if __name__=='__main__': main()
