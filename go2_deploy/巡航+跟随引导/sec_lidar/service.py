"""Shared latest lidar frame. Viewing never changes robot/mission state."""
import collections
import math
import threading
import time
from sec_common.lifecycle import WorkerGroup
from .protocol import SOURCES


class LidarService:
    def __init__(self, factory, source='raw'):
        if source not in SOURCES:raise ValueError('Unsupported lidar source')
        self.source=source
        self.factory=factory
        self.cv=threading.Condition()
        self.closed=threading.Event()
        self.transport=None
        self.demand=None
        self.latest=None
        self.sequence=0
        self.received=None
        self.ticks=collections.deque(maxlen=30)
        self.error=None
        self.workers=WorkerGroup(self.closed,[('sec-lidar-preview',self.worker)])

    def start(self):
        self.workers.start()

    def status(self):
        with self.cv:
            now=time.monotonic()
            age=(self.latest[0]['source_age_s']+now-self.received) if self.latest else None
            fps=(len(self.ticks)-1)/(self.ticks[-1]-self.ticks[0]) if len(self.ticks)>1 and self.ticks[-1]>self.ticks[0] and age is not None and age<1.5 else 0.
            meta=self.latest[0] if self.latest else {}
            return dict(available=True,connected=age is not None and age<1.5,
                        active=self.transport is not None,display_sequence=self.sequence,
                        age_s=age,source_hz=meta.get('source_hz'),received_hz=round(fps,1),
                        source_points=meta.get('source_points'),points=meta.get('points'),
                        frame_id=SOURCES[self.source]['frame_id'],topic=SOURCES[self.source]['topic'],
                        max_hz=10,max_points=6000,error=self.error,
                        age_origin='robot_receipt_plus_transport',motion_enabled=False)

    def frame(self, after, timeout=1.2):
        deadline=time.monotonic()+timeout
        with self.cv:
            self.demand=time.monotonic()
            self.cv.notify_all()
            while not self.closed.is_set():
                if self.latest and self.sequence!=after:
                    age=self.latest[0]['source_age_s']+time.monotonic()-self.received
                    if age<1.5:
                        return dict(self.latest[0],source_age_s=age,display_sequence=self.sequence),self.latest[1]
                left=deadline-time.monotonic()
                if left<=0:return None
                self.cv.wait(left)
        return None

    @staticmethod
    def delivered_age(meta, rtt):
        source,preparation=meta['source_age_s'],meta['response_time_s']
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in (source,preparation,rtt)):
            raise ValueError('Invalid lidar timing')
        if preparation>rtt+.01:raise ValueError('Lidar response time exceeds RTT')
        return source+max(0.,rtt-preparation)

    def worker(self):
        while not self.closed.is_set():
            with self.cv:
                if self.demand is None or time.monotonic()-self.demand>8:
                    self.cv.wait(.5);continue
                self.latest=None
                self.received=None
                self.ticks.clear()
                self.error='正在连接原生雷达'
            transport=None
            try:
                transport=self.factory()
                with self.cv:self.transport=transport
                transport.start()
                last_fresh=time.monotonic()
                while not self.closed.is_set():
                    with self.cv:
                        if time.monotonic()-self.demand>8:break
                    began=time.monotonic()
                    meta,body,rtt=transport.pull()
                    if meta['kind']=='frame':
                        age=self.delivered_age(meta,rtt)
                        if age<1.5:
                            with self.cv:
                                self.sequence+=1
                                self.latest=(dict(meta,source_age_s=age),body)
                                self.received=time.monotonic()
                                last_fresh=self.received
                                self.ticks.append(self.received)
                                self.error=None
                                self.cv.notify_all()
                        else:
                            with self.cv:self.error='传输数据已过期，等待新点云'
                    else:
                        with self.cv:self.error='等待新的雷达点云'
                    if time.monotonic()-last_fresh>7:
                        raise TimeoutError('连续7秒未收到新鲜点云，重新建立显示连接')
                    self.closed.wait(max(0.,.1-(time.monotonic()-began)))
            except (OSError,ValueError,EOFError,RuntimeError,KeyError,TypeError) as exc:
                with self.cv:
                    self.latest=None
                    self.received=None
                    self.ticks.clear()
                    self.error='雷达连接中断：'+str(exc)[:160]
                    self.cv.notify_all()
            finally:
                if transport:transport.close()
                with self.cv:
                    self.transport=None
                    self.latest=None
                    self.received=None
                    self.cv.notify_all()
            self.closed.wait(1)

    def close(self):
        self.closed.set()
        with self.cv:
            transport=self.transport
            self.cv.notify_all()
        if transport:transport.close()
        return self.workers.close(4)
