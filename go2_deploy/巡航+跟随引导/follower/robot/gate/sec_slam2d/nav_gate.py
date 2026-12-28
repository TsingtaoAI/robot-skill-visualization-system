"""Independent native DDS actuator watchdog. No command on startup."""
import argparse,fcntl,json,math,os,signal,struct,time
from pathlib import Path
from .live_map import atomic
from .nav_config import SPEED_LIMITS, supported_velocity
from .nav_velocity import PathVelocityShaper
from .nav_guidance import gate_allowed

def command_age(cmd):
    # Sample AFTER reading the command: the writer may replace it between
    # our loop-start timestamp and the read, which otherwise gives age < 0.
    return time.monotonic()-cmd.get('monotonic',0)

def readiness(s,low,now):
    if now-s.get('received',0)>.6 or now-low.get('received',0)>1:return '机身状态数据中断'
    # Firmware-specific profile observed on this Go2, 2026-10-11:
    # lying=(mode 0, code 1001, height .07), standing locked=(0,1002,.33),
    # operator-confirmed Start unlock=(0,100,.32). These are not universal
    # Unitree error enums; posture and freshness remain independent checks.
    if low.get('soc',0)<5:return '电量低于 5%'
    if low.get('remote_active'):return '遥控器已接管'
    # This Go2 reports mode=0 both lying (7 cm) and standing (33 cm).
    # Mode alone cannot distinguish its posture. Require measured height and
    # attitude, fresh telemetry, and the continuous stability interval below.
    if s.get('mode') not in (0,1,2,3):return '当前机身模式不支持导航'
    height=s.get('body_height',0);rpy=s.get('rpy',[])
    if not math.isfinite(height) or len(rpy)<2 or not all(math.isfinite(v) for v in rpy[:2]):return '机身姿态数据无效'
    if not .22<=height<=.45:return '机身高度未满足站立条件'
    if max(abs(v) for v in rpy[:2])>.4:return '机身倾斜过大'
    code=s.get('error_code')
    if code in (1001,1002):return '机身已起身但运动未解锁，请按遥控器 Start'
    if (s.get('mode')==0 and code!=100) or code not in (0,100):return '机身运动状态未识别，保持停车（状态字段 '+str(code)+'）'
    return None

def main():
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize,ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_,LowState_
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    ap=argparse.ArgumentParser();ap.add_argument('--session',required=True);ap.add_argument('--observe-only',action='store_true');a=ap.parse_args();root=Path(a.session).resolve();root.relative_to(Path('/home/unitree/nav_thesis_sec/slam2d_ws/live_sessions'))
    lock=open(root.parent/'motion.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ChannelFactoryInitialize(0,'eth0');client=None
    if not a.observe_only:client=SportClient();client.SetTimeout(.5);client.Init()
    sport={};low={};running=[True];active=None;blocked=set();seen_stand=set();reason='待机';last_move=0.;last_write=0.;stand_result=None;ready_since=None
    shaper=PathVelocityShaper()
    command_report={};last_stop=None;sent_count=0;last_trace=0.;trace=open(root/'motion_events.jsonl','a',buffering=1)
    def event(kind,**values):
        row=dict(event=kind,wall_time=time.time());row.update(values);trace.write(json.dumps(row,ensure_ascii=False)+'\n')
    def sc(m):
        sport.update(received=time.monotonic(),mode=int(m.mode),error_code=int(m.error_code),body_height=float(m.body_height),rpy=list(m.imu_state.rpy),velocity=list(m.velocity),yaw_speed=float(m.yaw_speed),position=list(m.position))
    def lc(m):
        raw=bytes(m.wireless_remote);keys=int.from_bytes(raw[2:4],'little');axes=struct.unpack_from('<5f',raw,4)
        low.update(received=time.monotonic(),soc=int(m.bms_state.soc),remote_active=bool(keys or max(abs(axes[i]) for i in (0,1,2,4))>.12))
    subs=[ChannelSubscriber('rt/sportmodestate',SportModeState_),ChannelSubscriber('rt/lowstate',LowState_)];subs[0].Init(sc,10);subs[1].Init(lc,10)
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:running.__setitem__(0,False))
    def stop(why):
        nonlocal active,reason,last_stop
        shaper.reset()
        if active:
            last_stop=dict(run_id=active,reason=why,wall_time=time.time(),command=command_report.copy());event('stop',**last_stop)
            blocked.add(active);client.Move(0.,0.,0.);client.StopMove();active=None
        reason=why
    try:
        while running[0] and not (root/'STOP_GATE').exists():
            now=time.monotonic();error=readiness(sport,low,now)
            ready_since=(ready_since or now) if error is None else None
            if error is None and now-ready_since<2:error='正在确认站立姿态稳定'
            if a.observe_only:
                if now-last_write>.2:
                    last_write=now;atomic(root/'body.json',dict(wall_time=time.time(),sport={k:v for k,v in sport.items() if k!='received'},soc=low.get('soc'),remote_active=low.get('remote_active'),ready=error is None,inhibit=error,active_run=None,blocked_runs=[],message='只读诊断：未创建运动接口',observe_only=True))
                time.sleep(.05);continue
            try:cmd=json.loads((root/'drive.json').read_text())
            except (OSError,ValueError):cmd={}
            if (root/'STOP_NAV').exists():cmd={};stop('已停止导航')
            age=command_age(cmd);fresh=math.isfinite(age) and 0<=age<.4
            if cmd.get('kind')=='stand' and fresh and cmd.get('nonce') not in seen_stand:
                seen_stand.add(cmd['nonce'])
                stand_ok=now-sport.get('received',0)<.6 and now-low.get('received',0)<1 and low.get('soc',0)>=5 and not low.get('remote_active',True) and max(abs(v) for v in sport.get('rpy',[9,9])[:2])<.4 and max(abs(v) for v in sport.get('velocity',[9,9]))<.05
                if stand_ok:
                    stop('正在起身');stand_result=dict(nonce=cmd['nonce'],code=client.StandUp());reason='起身请求返回 '+str(stand_result['code'])+'，请检查实际姿态'
                else:stand_result=dict(nonce=cmd['nonce'],code=-1,error=error or '起身条件未满足')
            run=cmd.get('run_id');values=cmd.get('velocity',[0,0,0])
            command_report=dict(run_id=run,kind=cmd.get('kind'),age_s=age,requested=values,sent_count=sent_count,last_sent=command_report.get('last_sent'),sdk_code=command_report.get('sdk_code'))
            valid=fresh and cmd.get('kind')=='move' and run and run not in blocked and not error and supported_velocity(values, lateral=cmd.get('motion_profile') in ('path','protective'))
            if valid and not gate_allowed(root,run,time.monotonic()):
                from .nav_guidance import read
                from .onboard_guest import local_contract
                if local_contract(read(root,'guidance_run.json'),run):
                    # Same run remains armed, but stale guest evidence can
                    # never forward nonzero Nav2 velocity to the robot.
                    values=[0.,0.,0.];shaper.reset()
                else:
                    valid=False
                    if active:stop("后视目标监督许可失效，已停止本次引导")
            if valid:
                if active and active!=run:stop('任务发生切换')
                if not active:event('start',run_id=run)
                outgoing=shaper.shape(values,now,run,cmd.get('motion_profile'))
                active=run;code=client.Move(*map(float,outgoing));last_move=now;reason='导航中'
                sent_count+=1;command_report.update(sent_count=sent_count,last_sent=list(outgoing),sdk_code=code,shaping=dict(shaper.report))
                if now-last_trace>=1:
                    last_trace=now;event('command',run_id=run,command=command_report.copy(),position=sport.get('position'),rpy=sport.get('rpy'),velocity=sport.get('velocity'),yaw_speed=sport.get('yaw_speed'))
                if code:stop('运动接口返回错误 '+str(code))
            elif active:stop(error or ('速度指令超时（%.3f 秒）'%age if not fresh else '收到停车指令' if cmd.get('kind')!='move' else '速度指令无效或任务被锁定'))
            if now-last_write>.2:
                last_write=now;atomic(root/'body.json',dict(wall_time=time.time(),sport={k:v for k,v in sport.items() if k!='received'},soc=low.get('soc'),remote_active=low.get('remote_active'),ready=error is None,inhibit=error,active_run=active,blocked_runs=list(blocked)[-20:],message=reason,stand_result=stand_result,command=command_report,last_stop=last_stop))
            time.sleep(.05)
    finally:
        stop('运动守护进程退出');trace.close();lock.close()

if __name__=='__main__':main()
