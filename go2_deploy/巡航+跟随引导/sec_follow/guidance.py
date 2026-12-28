"""Guest-guidance coordinator over console HTTP, never a velocity controller.

One explicit task starts one Nav2 run. Robot-local guest supervision retains
that run through brief pauses. Legacy runs retain their heartbeat contract.
No persisted intent can restart after a reboot.
"""
import json
import threading
import time
import uuid
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler
from .destinations import NoRedirect
from sec_common.guidance_policy import OBSERVATION_SECONDS


class Console:
    def __init__(self, token):
        self.token = token

    def __call__(self, path, body=None, timeout=2):
        req = Request('http://127.0.0.1:8902/api/navigation/' + path,
                      data=json.dumps(body).encode() if body is not None else None,
                      headers={'X-SEC-Token': self.token, 'Content-Type': 'application/json'})
        try:
            with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=timeout) as response:
                return json.loads(response.read(2_000_000))
        except HTTPError as exc:
            try:
                error = json.loads(exc.read(4096)).get('error', '导航请求失败')
                if isinstance(error, dict):
                    error = error.get('message', '导航请求失败')
            except ValueError:
                error = '导航请求失败'
            raise ValueError(str(error)) from exc


def evidence(person, escort_id):
    p = person.get('escort_preview') or {}
    ttl = p.get('valid_for_ms', 0)
    return (p.get('enabled') is True and p.get('session_id') == escort_id
            and p.get('handed_off') is True and p.get('phase') == 'eligible'
            and person.get('source') == 'depth' and not person.get('motion_enabled')
            and type(ttl) in (int, float) and 0 < ttl <= OBSERVATION_SECONDS*1000)


def onboard_binding(person):
    guest=(person.get('frame') or {}).get('onboard_guest') or {}
    target=person.get('target') or {}
    key=[target.get('id'),target.get('updated_at')]
    if (person.get('fresh') and guest.get('allowed') is True and guest.get('approved_track')
            and guest.get('session') and key[0] and guest.get('target_key')==key):
        return dict(session=guest['session'],target_key=key)
    return None


class Guidance:
    def __init__(self, person, console, clock=time.monotonic):
        self.person, self.console, self.clock = person, console, clock
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self.id = None
        self.escort_id = None
        self.requires_guest = True
        self.active = False
        self.job = None
        self.run = None
        self.last_browser = 0.
        self.supervisor = None
        self.value = dict(active=False, phase='idle', message='后视核验后可开始引导')
        self.nav_observation = ({}, 0.)
        self.nav_worker = threading.Thread(target=self._poll_navigation, name='sec-guidance-status', daemon=True)
        self.nav_worker.start()
        self.worker = threading.Thread(target=self._monitor, name='sec-guidance-monitor', daemon=True)
        self.worker.start()

    def status(self):
        with self.lock:
            return dict(self.value, active=self.active, id=self.id,
                        busy=bool(self.job and self.job.is_alive()))

    def touch(self, body):
        with self.lock:
            if body.get('id') == self.id and self.active:
                self.last_browser = self.clock()
        return self.status()

    def _valid(self, gid):
        with self.lock:
            if not self.active or self.id != gid: return False
            supervisor = self.supervisor
            browser_valid = (bool(self.run and self.run.get('execution_owner')=='onboard')
                             or self.clock()-self.last_browser < 3.)
        # Do not hold Guidance.lock while calling the reception owner (lock order).
        try:
            valid = bool(supervisor()) if supervisor is not None else browser_valid
        except Exception:
            valid = False
        with self.lock:
            return valid and self.active and self.id == gid

    def start(self, body, supervisor=None, *, destination=None):
        if body.get('rear_mount_confirmed') is not True:
            raise ValueError('请确认深度相机已固定朝后，现场具备行走条件')
        person = self.person.status()
        p = person.get('escort_preview') or {}
        if not evidence(person, p.get('session_id')) and not (
                supervisor is not None and p.get('enabled') is True and p.get('handed_off') is True
                and p.get('session_id') and person.get('source')=='depth'):
            raise ValueError('请先完成前后相机交接，并连续确认后方同一客人与有效距离')
        # Only the internal reception owner can select the next stop without
        # restarting the already confirmed front/rear identity handoff.
        destination = self.person.destinations.resolve(destination or p.get('destination'))
        return self.start_leg(destination, escort_id=p['session_id'], supervisor=supervisor)

    def start_leg(self, destination, escort_id=None, turn=False, supervisor=None):
        """Internal task adapter. No HTTP option can disable guest supervision."""
        with self.lock:
            if self.active or (self.job and self.job.is_alive()):
                raise ValueError('上一请求尚未结束，请等待状态确认，不要重复启动')
            self.id = uuid.uuid4().hex
            self.supervisor = supervisor
            self.escort_id = escort_id
            self.requires_guest = escort_id is not None
            self.active, self.run, self.last_browser = True, None, self.clock()
            self.nav_observation = ({}, 0.)
            self.value = dict(phase='planning', message='正在核对定位并规划引导路线', destination=destination)
            self.job = threading.Thread(target=self._start, args=(self.id, destination, turn), daemon=True)
            self.job.start()
            return self.status()

    def _start(self, gid, destination, turn=False):
        pending_run=None
        try:
            nav = self.console('status')
            current = nav.get('current') or {}
            if ((nav.get('status_evidence') or {}).get('freshness') != 'fresh'
                    or not current.get('active') or current.get('map_id') != destination['map_id']):
                raise ValueError('请先在导航工作台启动所选地图定位，并确认定位正确')
            if nav.get('guidance_contract_revision') != 'guest_permit_v1':
                raise ValueError('导航尚未加载引导监督，请结束定位后重新启动所选地图定位')
            if nav.get('motion_enabled') is not False or nav.get('starting_request'):
                raise ValueError('已有导航任务正在运行，请先停止原任务')
            if not self.requires_guest and nav.get('reception_contract_revision') != 'nav2_reception_v2':
                raise ValueError('请重新启动地图定位以加载接待流程')
            plan = self.console('turn-plan' if turn else 'plan', destination, timeout=25)
            if not self._valid(gid):
                return
            binding=None
            if self.requires_guest:
                ready = self._await_guest(gid, destination, nav, plan)
                if ready is None:return
                plan,binding=ready
            if not self._valid(gid):return
            if binding is not None and not nav.get('onboard_guidance_available'):
                raise ValueError('导航尚未加载机载引导，请重新启动地图定位')
            local_execution = bool(binding or (not self.requires_guest
                and nav.get('task_execution_policy') == 'onboard_navigation_owner_20261030'))
            if local_execution:
                pending_run=dict(run_id=None,session_id=current['id'],guidance_id=gid,execution_owner='onboard')
            result = self.console('start', dict(destination, plan_id=plan['id'],
                speed_revision=nav['speed_settings']['revision'], icp_apply=False, guidance_id=gid,
                guidance_requires_guest=self.requires_guest,onboard_guest=binding), timeout=30)
            run = dict(run_id=result['run_id'], session_id=result['session_id'], guidance_id=gid)
            if local_execution:
                run.update(execution_owner='onboard',previous_run_id=nav.get('run_id'))
            valid = self._valid(gid)
            with self.lock:
                self.run = run
                valid = valid and self.active and self.id == gid
                if valid:
                    self.value.update(phase='guiding', message='导航已受理，等待监督确认', started=self.clock())
            if not valid:
                self.console('guidance-stop', run, timeout=25)
        except Exception as exc:
            if pending_run:
                # Start may have succeeded on the robot even if its reply was
                # lost. Reclaim that exact guidance ID, never a later task.
                threading.Thread(target=self._stop_run,args=(pending_run,),daemon=True).start()
            with self.lock:
                if self.id == gid:
                    self.active = False
                    self.value.update(phase='error', message=str(exc)[:240] + '；未确认结束前请勿重复启动')
        finally:
            with self.lock:
                if self.id == gid and self.run is None:
                    self.active = False

    def _await_guest(self, gid, destination, original_nav, plan):
        """Wait without a motor run; only the still-owned preview may resume.

        Long waits refresh the plan after the guest returns. A user stop, another
        preview or a localization-session change revokes this pending start.
        """
        began=planned=self.clock()
        waiting=False
        while self._valid(gid) and not self.closed.is_set():
            if self.clock()-began>=120.:
                raise ValueError('规划后等待同一客人超过120秒，请重新部署接待')
            person=self.person.status()
            preview=person.get('escort_preview') or {}
            if preview.get('enabled') is not True or preview.get('session_id')!=self.escort_id:
                raise ValueError('前后视交接已取消或被替换，禁止自动启动')
            allowed=evidence(person,self.escort_id)
            binding=onboard_binding(person)
            if original_nav.get('onboard_guidance_available'):allowed=allowed and binding is not None
            if allowed and not waiting:return plan,binding
            current=self.console('status')
            if ((current.get('current') or {}).get('id')!=(original_nav.get('current') or {}).get('id')
                    or not (current.get('current') or {}).get('active')
                    or (current.get('status_evidence') or {}).get('freshness')!='fresh'
                    or current.get('motion_enabled') is not False or current.get('starting_request')
                    or current.get('state') in ('stopped','closed','error')):
                raise ValueError('等待客人期间导航被停止、替换或失联，禁止自动启动')
            if current.get('state')!='planned' or (current.get('plan') or {}).get('id')!=plan['id']:
                # The workstation's 5 Hz snapshot can lag the plan response.
                # Wait boundedly for that exact plan, never authorize another.
                if self.clock()-planned>1.:
                    raise ValueError('等待客人期间路线已变化，禁止自动启动')
                waiting=True;self.closed.wait(.1);continue
            if not self._valid(gid):return None
            if allowed:
                if self.clock()-planned>60.:
                    plan=self.console('plan',destination,timeout=25)
                    planned=self.clock()
                    continue  # Recheck guest and ownership after the slow planner.
                return plan,binding
            with self.lock:
                if self.active and self.id==gid:
                    self.value.update(phase='guest_wait',guest_hold=True,
                        message='路线已准备，停车等待后方同一客人与距离重新确认')
            waiting=True
            self.closed.wait(.1)
        return None

    def stop(self):
        with self.lock:
            self.active = False  # Revoke before any network operation.
            self.last_browser = 0.
            run = dict(self.run) if self.run else None
            self.value.update(phase='stopped', message='引导已取消；等待机载停车状态确认')
        if run:
            threading.Thread(target=self._stop_run, args=(run,), daemon=True).start()
        return self.status()

    def _stop_run(self, run):
        # A stopped onboard task must not rely on expiry of a PC heartbeat.
        # Retry the exact cancelled run; a later run cannot be stopped by it.
        while True:
            try:
                self.console('guidance-stop', run, timeout=25)
                return
            except Exception:
                if run.get('execution_owner')!='onboard':return
                try:
                    nav=self.console('status',timeout=1.)
                    if ((nav.get('status_evidence') or {}).get('freshness')=='fresh'
                            and ((nav.get('current') or {}).get('id')!=run['session_id']
                                 or (nav.get('guidance_id') and nav.get('guidance_id')!=run['guidance_id']))):
                        return
                except Exception:pass
                if self.closed.wait(.5):return

    def _poll_navigation(self):
        """Slow status reads cannot delay the short-lived guest proof relay."""
        while not self.closed.wait(.1):
            with self.lock:
                gid, run = self.id, dict(self.run) if self.run else None
                active = self.active
            if not active or not run:
                continue
            began = self.clock()
            try:
                nav = self.console('status', timeout=.8)
            except Exception:
                nav = {}
            with self.lock:
                if self.active and self.id == gid and self.run == run:
                    # Include HTTP time in the observation's age, never reset it
                    # on a later cache read. Session/run checks remain in monitor.
                    self.nav_observation = (nav, began)
            self.closed.wait(max(0., .3-(self.clock()-began)))

    def _monitor(self):
        while not self.closed.wait(.08):
            with self.lock:
                gid, run, escort_id = self.id, dict(self.run) if self.run else None, self.escort_id
                active = self.active
                nav, fetched = self.nav_observation
            if not active:
                continue
            if not self._valid(gid):
                self.stop()
                continue
            if not run:
                continue
            try:
                now = self.clock()
                current = nav.get('current') or {}
                fresh = ((nav.get('status_evidence') or {}).get('freshness') == 'fresh'
                         and 0 <= now-fetched < 1.
                         and current.get('id') == run['session_id'] and nav.get('run_id') == run['run_id'])
                if run.get('execution_owner')=='onboard':
                    observed=((nav.get('status_evidence') or {}).get('freshness')=='fresh' and 0<=now-fetched<1.)
                    completed=(observed and current.get('id')==run['session_id'] and nav.get('motion_enabled') is False
                               and (nav.get('last_stop') or {}).get('run_id')==run['run_id'])
                    if completed:fresh=True
                    # Start acknowledgement and telemetry have separate paths.
                    # The preceding turn's cached snapshot cannot replace the
                    # newly accepted run, even if its HTTP read is recent.
                    replaced=(current.get('id')!=run['session_id'] or
                              nav.get('run_id') not in (None,run['run_id'],run.get('previous_run_id')))
                    if observed and not completed and replaced:
                        with self.lock:
                            if self.id==gid:
                                self.active=False
                                self.value.update(phase='stopped',message='原引导已结束或被其他任务替换')
                        continue
                    if not fresh:
                        with self.lock:
                            if self.id==gid:self.value.update(message='控制台状态暂未更新；机载继续执行已接收的任务',execution_owner='onboard')
                        continue
                if fresh and nav.get('motion_enabled') is False:
                    with self.lock:
                        if self.id == gid:
                            self.active = False
                            guest_wait = self.requires_guest and nav.get('state') == 'guidance_wait'
                            self.value.update(phase='arrived' if nav.get('state') == 'arrived' else 'stopped', navigation_state=nav.get('state'), guest_hold=guest_wait,
                                              message=nav.get('message', '导航已结束'))
                    continue
                if run.get('execution_owner')=='onboard':
                    guest=nav.get('guest_supervision') or {}
                    with self.lock:
                        if self.id==gid and self.active:
                            self.value.update(message=nav.get('message','机载引导中'),execution_owner='onboard',
                                guest_hold=self.requires_guest and not guest.get('allowed',False),distance_m=guest.get('distance_m'),
                                navigation_state=nav.get('state'))
                    continue
                # Timestamp before sampling; slow computation consumes the proof budget.
                sampled = self.clock()
                person = self.person.status() if self.requires_guest else {}
                p = person.get('escort_preview') or dict(valid_for_ms=0)
                allowed = (not self.requires_guest or evidence(person, escort_id)) and self._valid(gid)
                until = sampled + p.get('valid_for_ms', 0)/1000 if allowed and self.requires_guest else 0.
                if not self._valid(gid):
                    continue
                self.console('heartbeat', dict(run, view_fresh=fresh,
                    guidance_until=until, client=dict(visibility='visible')), timeout=.5)
                with self.lock:
                    if self.id == gid and self.active:
                        self.value.update(message=(nav.get('message', '导航中') if allowed else '后方目标或距离未满足条件，正在停车'),
                                          guest_hold=self.requires_guest and not allowed,
                                          distance_m=p.get('distance_m'), navigation_state=nav.get('state'))
            except Exception as exc:
                # Do not manufacture a successful heartbeat or restart on a network fault.
                with self.lock:
                    if self.id == gid and self.active:
                        self.value.update(message='监督通信异常，机载许可到期停车：' + str(exc)[:120])

    def close(self):
        self.stop()
        self.closed.set()
        self.worker.join(timeout=2)
        self.nav_worker.join(timeout=1)
