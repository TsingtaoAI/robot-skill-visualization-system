"""Install the optional SDK image API dependencies into a separate Python 3.8 overlay."""
import pathlib, sys, subprocess, os, zipfile
P=pathlib.Path(__file__).resolve().parents[1]
R=P/'robot'
if sys.version_info[:2]!=(3,8):
    raise SystemExit('Use /usr/bin/python3 on the Jetson')
extra=R/'sdk_images'
extra.mkdir(exist_ok=True)
for d,pattern in [('sdk-extra-py38','numpy-*-cp38-cp38-*.whl'),('py311-arm64','opencv_python-*-cp37-abi3-*.whl')]:
    wheel,=(P/'deps'/d).glob(pattern)
    with zipfile.ZipFile(wheel) as z:
        z.extractall(extra)
env=dict(os.environ,PYTHONPATH=str(extra)+':'+str(R/'py38'),LD_LIBRARY_PATH=str(R/'dds/lib')+':'+str(R/'libs'))
subprocess.run(['/usr/bin/python3','-S','-B','-c','import numpy,cv2; from unitree_sdk2py.go2.sport.sport_client import SportClient; print(numpy.__version__,cv2.__version__)'],env=env,cwd=R,check=True)
print('Optional SDK image libraries OK. Default motion gate unchanged.')

