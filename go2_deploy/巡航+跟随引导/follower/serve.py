"""Local Jetson console. Only the SSH-forwarded loopback endpoint is supported."""
import argparse, hmac, json, os, secrets, struct, sys, signal
import http.client, threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
BASE=Path(__file__).resolve().parent
ROOT=BASE/'robot'
WEB=BASE/'console/sec_console/web'
sys.path.insert(0,str(ROOT))
from trajectory_control import control
TOKEN=secrets.token_urlsafe(28)
READ={'status','preview'}
WRITE={'start','stop','select','clear','trial_start','trial_stop'}
def allowed(given):
    return isinstance(given,str) and given.isascii() and hmac.compare_digest(TOKEN,given)
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass  # Keep the token out of access logs.
    def setup(self):
        super().setup()
        self.connection.settimeout(10)
    def reply(self,status,b,kind='application/json; charset=utf-8'):
        if isinstance(b,dict):
            b=json.dumps(b,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(b)))
        self.send_header('Cache-Control','no-store')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','DENY')
        self.end_headers()
        self.wfile.write(b)
    def fail(self,code,message):
        return self.reply(code,{'error':{'message':message}})
    def request_api(self):
        u=urlsplit(self.path)
        host=self.headers.get('Host','')
        if host not in ['localhost:'+str(self.server.server_port),'127.0.0.1:'+str(self.server.server_port)]:
            return self.fail(403,'请按终端显示的本地地址访问')
        if self.command=='GET' and u.path in ('/','/follow','/follow-observation.js'):
            if not allowed(parse_qs(u.query).get('token',[''])[0]):
                return self.fail(403,'请打开终端显示的完整链接')
            if u.path.endswith('.js'):
                return self.reply(200,(WEB/'follow-observation.js').read_bytes(),'text/javascript; charset=utf-8')
            page=(WEB/'follow.html').read_bytes().replace(b'__TOKEN__',TOKEN.encode())
            return self.reply(200,page,'text/html; charset=utf-8')
        if not allowed(self.headers.get('X-SEC-Token')):
            return self.fail(403,'页面已过期，请用本次启动链接重新打开')
        if not u.path.startswith('/api/follow/'):
            return self.fail(404,'路径无效')
        name=u.path[len('/api/follow/'):]
        if name not in (READ if self.command=='GET' else WRITE):
            return self.fail(405,'请求不可用')
        body={'action':name}
        if self.command=='POST':
            origin=self.headers.get('Origin')
            if origin is not None and origin!='http://'+host:
                return self.fail(403,'来源无效')
            if self.headers.get_content_type()!='application/json':
                return self.fail(415,'需要 JSON')
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=4096:
                return self.fail(400,'请求大小无效')
            d=json.loads(self.rfile.read(n))
            if not isinstance(d,dict) or d.keys()-{'session','track_id','confirmed_clear'}:
                return self.fail(400,'参数无效')
            if name in ('select','trial_start') and (type(d.get('track_id')) is not int or d['track_id']<0):
                return self.fail(400,'请选择人物')
            if name=='trial_start' and d.get('confirmed_clear') is not True:
                return self.fail(400,'需要确认现场情况')
            body.update(d)
        state,jpeg=self.server.backend(body)
        if name=='preview':
            raw=json.dumps(state,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
            return self.reply(200,struct.pack('<I',len(raw))+raw+jpeg,'application/octet-stream')
        return self.reply(200,state)
    def do_GET(self):
        try:
            self.request_api()
        except (BrokenPipeError,ConnectionResetError,TimeoutError):
            pass
        except ValueError as exc:
            self.fail(400,str(exc))
        except Exception as exc:
            print(type(exc).__name__,str(exc),file=sys.stderr)
            self.fail(500,'机载请求失败，请查终端与 worker.log')
    do_POST=do_GET

def check():
    calls=[]
    def mock(body):
        calls.append(body)
        return {'state':'idle','alive':False},b''
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        server.backend=mock
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            def call(method,path,status,body=None,auth=True):
                c=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
                headers={'Content-Type':'application/json'}
                if auth:headers['X-SEC-Token']=TOKEN
                c.request(method,path,None if body is None else json.dumps(body),headers)
                r=c.getresponse()
                raw=r.read()
                c.close()
                assert r.status==status,(path.split('?')[0],r.status)
                return raw
            assert TOKEN.encode() in call('GET','/follow?token='+TOKEN,200)
            assert b'X-SEC-Token' in call('GET','/follow-observation.js?token='+TOKEN,200)
            call('GET','/api/follow/status',403,auth=False)
            call('GET','/api/follow/start',405)
            call('POST','/api/follow/select',400,{'action':'start','track_id':0})
            call('POST','/api/follow/trial_start',400,{'track_id':0})
            call('POST','/api/follow/select',200,{'session':'test','track_id':0})
            assert calls==[dict(session='test',action='select',track_id=0)]
            raw=call('GET','/api/follow/preview',200)
            assert struct.unpack('<I',raw[:4])[0]==len(raw)-4
            assert json.loads(raw[4:])['state']=='idle'
            print('Console mock HTTP checks OK')
        finally:
            server.shutdown()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    if a.check:return check()
    if not (ROOT/'.installed').is_file():
        p.error('请先运行 bash install.sh')
    os.umask(0o077)
    with ThreadingHTTPServer(('127.0.0.1',8921),Handler) as server:
        server.backend=control
        print('http://127.0.0.1:8921/follow?token='+TOKEN,flush=True)
        print('请先停止跟随并结束观察，再退出终端。关闭网页不会自动停车。',flush=True)
        def interrupted(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,interrupted)
        signal.signal(signal.SIGHUP,interrupted)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            state,_=control({'action':'status'})
            if state.get('session') and (state.get('alive') or state.get('motion_trial',{}).get('active')):
                control({'action':'stop','session':state['session']})

if __name__=='__main__':main()

