"""Own a passive ROS reader independently of the operator's browser connection."""
import os
from pathlib import Path
import subprocess


class LidarOwner:
    def __init__(self,root,run):
        self.root=Path(root);self.run=Path(run);self.process=None;self.log=None
        self.output=self.run/'front_lidar.json';self.stop_file=self.run/'STOP_LIDAR'

    def start(self,seconds=0.,local_map=False):
        env=os.environ.copy()
        env.update(ROS_DOMAIN_ID='0',ROS_LOCALHOST_ONLY='0',RMW_IMPLEMENTATION='rmw_cyclonedds_cpp',
            CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="eth0"/></Interfaces></General></Domain></CycloneDDS>',
            OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        argv=['bash','-c','source /opt/ros/foxy/setup.bash && source /home/unitree/cyclonedds_ws/install/local_setup.bash && exec /usr/bin/python3 "$@"',
              'opf-front-reader',str(self.root/'read_front_lidar.py'),'--output',str(self.output),
              '--stop-file',str(self.stop_file),'--seconds',str(seconds)]
        if local_map:argv.append('--local-map')
        self.log=(self.run/'front_lidar.log').open('wb')
        try:self.process=subprocess.Popen(argv,cwd=self.root,env=env,stdin=subprocess.DEVNULL,stdout=self.log,stderr=subprocess.STDOUT)
        except BaseException:self.log.close();self.log=None;raise

    def stop(self):
        if self.process and self.process.poll() is None:
            self.stop_file.touch()
            try:self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        if self.log:self.log.close();self.log=None
