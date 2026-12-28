"""Local pipe adapter; each pull requests a fresh authenticated UDP frame."""
import argparse,json,os,select,socket,struct,sys,time
from pathlib import Path
from preview_datagrams import Codec,Assembly

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--host',required=True);ap.add_argument('--key',required=True);a=ap.parse_args()
    codec=Codec(Path(a.key).read_bytes());sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sock.connect((a.host,18922))
    last=None;received=0
    try:
        while select.select([sys.stdin],[],[],12)[0]:
            if sys.stdin.readline().strip()!='next':break
            rid=os.urandom(12);assembly=Assembly(codec,rid);began=time.monotonic();deadline=began+.25;frame=None
            sock.send(codec.request(rid))
            while time.monotonic()<deadline:
                sock.settimeout(max(.001,deadline-time.monotonic()))
                try:
                    packet=sock.recv(1400);frame=assembly.accept(packet)
                    if frame:break
                except socket.timeout:break
                except Exception:continue
            if frame:
                n=struct.unpack('<I',frame[:4])[0];s=json.loads(frame[4:4+n]);jpg=frame[4+n:]
                s['age_s']+=(time.monotonic()-began);last=(s,jpg);received=time.monotonic()
            if last and time.monotonic()-received<1.:
                s=dict(last[0]);s['age_s']+=time.monotonic()-received;s['preview_missed']=frame is None
                s['udp_transport_ms']=(time.monotonic()-began)*1000;jpg=last[1]
            else:s=dict(udp_unavailable=True);jpg=b''
            raw=json.dumps(s,ensure_ascii=False,separators=(',',':')).encode();payload=struct.pack('<I',len(raw))+raw+jpg
            sys.stdout.buffer.write(struct.pack('<I',len(payload))+payload);sys.stdout.buffer.flush()
    finally:sock.close()
if __name__=='__main__':main()
