"""Private-key authenticated UDP preview, owned by one observation worker."""
import argparse,json,socket,struct,time
from pathlib import Path
from collections import deque
from opfollower.preview_datagrams import Codec

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parent;run=Path(a.run).resolve();run.relative_to(root/'runtime')
    codec=Codec((root/'config/follow_preview.key').read_bytes());seen=deque(maxlen=128)
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sock.bind(('0.0.0.0',18922));sock.settimeout(.2)
    try:
        while not (run/'STOP').exists():
            try:packet,peer=sock.recvfrom(1400)
            except socket.timeout:continue
            try:
                request=codec.open(packet)
                if len(request)!=13 or request[:1]!=b'Q' or request[1:] in seen:continue
                rid=request[1:];seen.append(rid)
                raw=(run/'preview.bin').read_bytes();n=struct.unpack('<I',raw[:4])[0];s=json.loads(raw[4:4+n])
                s['age_s']=max(0,time.monotonic()-s['capture_monotonic']);s['preview_channel']='encrypted_udp'
                s.pop('camera_intrinsics',None)
                encoded=json.dumps(s,ensure_ascii=False,separators=(',',':')).encode()
                payload=struct.pack('<I',len(encoded))+encoded+raw[4+n:]
                for data in codec.fragments(rid,payload):sock.sendto(data,peer)
            except Exception:
                # Invalid/auth-failed datagrams get no reply; preview cannot affect the worker.
                continue
    finally:sock.close()
if __name__=='__main__':main()
