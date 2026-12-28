"""Independent authenticated, read-only native lidar web viewer."""
import argparse
import fcntl
import json
import secrets
import signal
import struct
import time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs,urlparse
from sec_common.config import load_config
from .service import LidarService
from .transport import LidarTransport


def make_handler(service, token, web):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*unused):pass
        def reply(self,code,raw=b'',kind='application/json',headers=None):
            self.send_response(code)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(raw)))
            self.send_header('Cache-Control','no-store')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('X-Content-Type-Options','nosniff')
            for k,v in (headers or {}).items():self.send_header(k,str(v))
            self.end_headers()
            if raw:self.wfile.write(raw)
        def do_GET(self):
            try:
                self.connection.settimeout(3)
                url=urlparse(self.path);query=parse_qs(url.query)
                supplied=self.headers.get('X-SEC-Token') or query.get('token',[''])[0]
                if not secrets.compare_digest(supplied,token):
                    self.reply(401,b'{"error":"unauthorized"}');return
                if url.path=='/status':
                    self.reply(200,json.dumps(service.status(),allow_nan=False).encode());return
                if url.path=='/frame':
                    try:
                        after=int(query.get('after',['-1'])[0])
                        if not -1<=after<2**53:raise ValueError()
                    except ValueError:self.reply(400,b'{"error":"invalid_sequence"}');return
                    began=time.monotonic();frame=service.frame(after)
                    if frame is None:self.reply(204,kind='application/octet-stream');return
                    meta,body=frame
                    header=json.dumps(meta,allow_nan=False,separators=(',',':')).encode()
                    self.reply(200,struct.pack('<II',len(header),len(body))+header+body,'application/octet-stream',
                               {'X-SEC-Frame-Id':meta['display_sequence'],
                                'X-SEC-Frame-Age-Ms':round(meta['source_age_s']*1000),
                                'X-SEC-Frame-Wait-Ms':round((time.monotonic()-began)*1000)})
                    return
                files={'/':('index.html','text/html; charset=utf-8'),
                       '/view.js':('view.js','text/javascript; charset=utf-8'),
                       '/style.css':('style.css','text/css; charset=utf-8')}
                if url.path not in files:self.reply(404,b'{"error":"not_found"}');return
                name,kind=files[url.path]
                self.reply(200,(web/name).read_text(encoding='utf8').replace('__TOKEN__',token).encode(),kind)
            except (BrokenPipeError,ConnectionResetError,TimeoutError,OSError):pass
    return Handler


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--port',type=int,default=8912)
    args=parser.parse_args()
    path=Path(args.config).resolve();cfg=load_config(path,'console')
    data=(path.parent/cfg.get('data_dir','data')).resolve()
    token=json.loads((data/'access_token.json').read_text())['token']
    lock=(data/'lidar_service.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Re-read only on opening a new read channel after an address change.
    source=cfg.get('lidar',{}).get('source','raw')
    service=LidarService(lambda:LidarTransport(load_config(path,'console')['robot'],source),source)
    server=None
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        server=ThreadingHTTPServer((cfg.get('bind','0.0.0.0'),args.port),
                                  make_handler(service,token,Path(__file__).parent/'web'))
        service.start()
        print('SEC_LIDAR_READY',args.port,flush=True)
        server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        service.close()
        if server:server.server_close()
        lock.close()


if __name__=='__main__':main()
