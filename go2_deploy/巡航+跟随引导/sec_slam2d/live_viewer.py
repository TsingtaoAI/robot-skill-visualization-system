import argparse,json,secrets,time
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlparse,parse_qs

PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SEC 实时建图测试</title><style>
*{box-sizing:border-box}body{margin:0;background:#101821;color:#e3edf4;font:15px system-ui}header{padding:22px 24px;border-bottom:1px solid #34495a}h1{margin:0 0 8px;font-size:24px}.muted{color:#a5bdcc;font-size:13px;line-height:1.6}.status{margin:18px 24px;padding:16px;background:#483c27;border:1px solid #ac8742;border-radius:8px}main{padding:0 24px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.panel{background:#1b2a38;border:1px solid #3a5063;border-radius:8px;overflow:hidden}.panel h2{font-size:16px;padding:14px;margin:0}.panel p{padding:0 14px;margin:0 0 10px;min-height:42px}canvas{display:block;width:100%;height:360px;background:#0b151e}.metrics{display:flex;flex-wrap:wrap;gap:24px;padding:18px 0;font-size:17px}button,select{background:#304b60;color:white;border:1px solid #658298;padding:8px;border-radius:5px}pre{white-space:pre-wrap;font-size:12px}details{margin:18px 0}@media(max-width:1000px){.cards{grid-template-columns:1fr}}</style>
<header><h1>SEC · 实时建图测试</h1><div class="muted">原生去畸变点云 → 二维扫描 → SLAM Toolbox。只采集与建图，不发送运动命令。此页没有回放动画。</div></header>
<div class="status" id="status">正在等待实时数据接入。机器狗先保持站定。</div><main><div id="saved" class="muted"></div><div class="metrics"><span id="counts">扫描：等待</span><span id="position">位置：等待</span><span id="age">数据状态：等待</span><label>观察范围 <select id="range"><option value="2">±2 米</option><option value="4" selected>±4 米</option><option value="8">±8 米</option></select></label></div>
<div class="cards"><section class="panel"><h2>① 当前二维扫描（随机身转动）</h2><p class="muted">黄色为最新扫描；上方是机身坐标 X 正方向。扫描序号用于确认是否持续刷新。</p><canvas id="scan"></canvas></section><section class="panel"><h2>② 最近扫描叠加（固定 odom 坐标）</h2><p class="muted">蓝色为最近扫描，黄色为最新扫描。转向后，同一堵墙应基本保持位置。</p><canvas id="world"></canvas></section><section class="panel"><h2>③ SLAM Toolbox 实时地图</h2><p class="muted">黑色障碍、白色已观测空地、灰色未知。静止时地图可能不变；不补墙、不补矩形。</p><canvas id="map"></canvas></section></div><details><summary>实时状态与记录位置</summary><pre id="detail"></pre></details></main>
<script>const $=x=>document.querySelector(x),token=new URLSearchParams(location.search).get('token');let data=null,trail=[],lastStamp=null,lastFetch=0;
function cv(id){let e=$(id),d=devicePixelRatio||1;e.width=e.clientWidth*d;e.height=e.clientHeight*d;let c=e.getContext('2d');c.scale(d,d);c.fillStyle='#0b151e';c.fillRect(0,0,e.clientWidth,e.clientHeight);return[c,e.clientWidth,e.clientHeight]}
function grid(c,w,h){let r=+$('#range').value,s=Math.min(w,h)/(2*r);c.strokeStyle='#243c4e';for(let i=-r;i<=r;i++){c.beginPath();c.moveTo(w/2+i*s,0);c.lineTo(w/2+i*s,h);c.stroke();c.beginPath();c.moveTo(0,h/2-i*s);c.lineTo(w,h/2-i*s);c.stroke()}return s}
function dots(c,w,h,p,s,color,body=false){c.fillStyle=color;for(let v of p||[]){let x=body?-v[1]:v[0],y=body?v[0]:v[1];c.fillRect(w/2+x*s-1,h/2-y*s-1,2,2)}}
function draw(){if(!data)return;let v=data.snapshot||{},scan=v.scan||{};let[c,w,h]=cv('#scan'),s=grid(c,w,h);dots(c,w,h,scan.xy,s,'#ffd167',true);c.fillStyle='#ec7165';c.fillRect(w/2-3,h/2-3,6,6);
[c,w,h]=cv('#world');s=grid(c,w,h);for(let p of trail)dots(c,w,h,p,s,'#35698c');dots(c,w,h,scan.world_xy,s,'#ffd167');let pose=v.pose;if(pose){c.fillStyle='#ed7768';c.beginPath();c.arc(w/2+pose[0]*s,h/2-pose[1]*s,4,0,7);c.fill()}
[c,w,h]=cv('#map');let m=v.map;if(m){let imcv=document.createElement('canvas');imcv.width=m.w;imcv.height=m.h;let cc=imcv.getContext('2d'),im=cc.createImageData(m.w,m.h);for(let y=0;y<m.h;y++)for(let x=0;x<m.w;x++){let a=m.data[y*m.w+x],k=((m.h-1-y)*m.w+x)*4,n=a<0?110:a>50?12:238;im.data[k]=im.data[k+1]=im.data[k+2]=n;im.data[k+3]=255}cc.putImageData(im,0,0);let z=Math.min((w-20)/m.w,(h-20)/m.h),ox=(w-z*m.w)/2,oy=(h-z*m.h)/2;c.imageSmoothingEnabled=false;c.drawImage(imcv,ox,oy,m.w*z,m.h*z);let p=v.map_pose;if(p){c.fillStyle='#e85f45';c.beginPath();c.arc(ox+(p[0]-m.origin[0])/m.resolution*z,oy+(m.h-(p[1]-m.origin[1])/m.resolution)*z,4,0,7);c.fill()}}}
async function refresh(){try{let r=await fetch('/state?token='+encodeURIComponent(token),{cache:'no-store'});if(!r.ok)throw Error('页面连接失败 '+r.status);data=await r.json();lastFetch=Date.now();let v=data.snapshot||{},stale=data.mirror_age_s>4||data.backend_age_s>4||v.cloud_age_s>3;let ready=v.state==='running'&&v.map&&v.scan&&!stale;$('#status').textContent=stale?'数据已停止更新，请保持站定；保留的图像不是实时数据。':ready?'实时建图中。先保持站定，确认扫描序号持续增长，再按测试指示遥控转向。':v.error||data.message||'正在接入实时数据，先保持站定。';$('#status').style.background=ready?'#163f38':'#483c27';$('#counts').textContent=`扫描 ${v.scans||0} / 输入 ${v.emitted||0} · 地图更新 ${v.map_updates||0}`;$('#age').textContent='数据延迟 '+(v.cloud_age_s==null?'等待':v.cloud_age_s.toFixed(1)+' 秒');$('#position').textContent=v.pose?`相对起点 ${v.pose[0].toFixed(2)}, ${v.pose[1].toFixed(2)} m · ${(v.pose[2]*180/Math.PI).toFixed(1)}°`:'位置：等待';if(v.scan&&v.scan.stamp!==lastStamp){lastStamp=v.scan.stamp;trail.push(v.scan.world_xy||[]);if(trail.length>120)trail.shift()}$('#detail').textContent=JSON.stringify({...data,snapshot:{...v,map:v.map?{w:v.map.w,h:v.map.h,resolution:v.map.resolution}:null,scan:v.scan?{stamp:v.scan.stamp,count:v.scan.count}:null}},null,2);draw()}catch(e){$('#status').textContent='连接中断：'+e.message;$('#status').style.background='#483c27'}finally{setTimeout(refresh,1000)}}$('#range').onchange=draw;window.onresize=draw;refresh();</script></html>'''

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--port',type=int,default=8901);a=ap.parse_args();root=Path(__file__).resolve().parent;info=root/'viewer_live.json';token=json.loads(info.read_text())['token'] if info.exists() else secrets.token_urlsafe(24)
    info.write_text(json.dumps(dict(port=a.port,token=token,url='http://127.0.0.1:%d/?token=%s'%(a.port,token))))
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            if not secrets.compare_digest(parse_qs(urlparse(self.path).query).get('token',[''])[0],token):self.send_error(403);return
            if urlparse(self.path).path=='/':body=PAGE.encode();kind='text/html; charset=utf-8'
            elif urlparse(self.path).path=='/state':
                p=root/'live_latest.json'
                if p.exists():v=json.loads(p.read_text());v['mirror_age_s']=max(0.,time.time()-p.stat().st_mtime)
                else:v=dict(message='实时窗口已就绪，正在连接雷达与建图节点。先保持站定。',mirror_age_s=0,backend_age_s=0)
                saved=root/'live_saved.json'
                if saved.exists():v['saved']=json.loads(saved.read_text())
                body=json.dumps(v).encode();kind='application/json'
            elif urlparse(self.path).path.lstrip('/') in ('map.png','map.pgm','map.yaml','navigation_map.zip'):
                saved=root/'live_saved.json'
                if not saved.exists():self.send_error(404);return
                directory=Path(json.loads(saved.read_text())['directory']).resolve();directory.relative_to(root)
                name=urlparse(self.path).path.lstrip('/');p=directory/name
                if not p.is_file():self.send_error(404);return
                body=p.read_bytes();kind='image/png' if name.endswith('.png') else 'application/zip' if name.endswith('.zip') else 'application/octet-stream'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.send_header('Referrer-Policy','no-referrer');self.end_headers();self.wfile.write(body)
    ThreadingHTTPServer(('0.0.0.0',a.port),Handler).serve_forever()

if __name__=='__main__':main()
