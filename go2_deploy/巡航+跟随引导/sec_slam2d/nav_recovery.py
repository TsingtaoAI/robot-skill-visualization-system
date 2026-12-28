"""Bounded, nonblocking recovery of a rejected local trajectory.

No ROS or motor dependencies. The coordinator must keep renewing zero velocity
and checking its independent sensor, operator and lease guards while active.
"""

def recoverable_controller_failure(status, log):
    if status != 6 or 'Failed to make progress' in log:
        return False
    return any(text in log for text in (
        'No valid trajectories', 'No legal trajectories',
        'No valid trajectory', 'detected collision ahead'))


class ControllerRecovery:
    def __init__(self, send_plan, prepare_path, send_follow,
                 max_attempts=None, max_wait=20., needs_alignment=None):
        self.send_plan=send_plan;self.prepare_path=prepare_path
        self.send_follow=send_follow
        self.needs_alignment=needs_alignment
        self.max_attempts=max_attempts;self.max_wait=max_wait
        self.active=False;self.future=None;self.action=None;self.ack=False
        self.reset()

    def _discard(self):
        # A ROS goal acknowledgement can arrive after a stop or timeout.
        # Cancel that late goal too; never let it survive into a later run.
        if self.ack and self.future is not None:
            def cancel_late(future):
                try:
                    handle=future.result()
                    if handle and handle.accepted:handle.cancel_goal_async()
                except Exception:pass
            self.future.add_done_callback(cancel_late)
        if self.action is not None:
            try:self.action.cancel_goal_async()
            except Exception:pass
        self.future=None;self.action=None;self.ack=False

    def cancel(self):
        self._discard();self.active=False
        self.hold_since=None;self.hold_barrier=None

    def suspend_for_link(self, now):
        """Cancel pending actions and return an old-action completion barrier.

        Reuse _discard's late-ack cancellation. A new path cannot start while
        an old FollowPath acknowledgement/result is still outstanding.
        Charge work already spent, but not the network wait or a second retry
        for the same interrupted attempt.
        """
        settled = self._completion_barrier()
        if self.active:
            self.spent += self._elapsed(now)
            self.attempts = max(0, self.attempts-1)
        self.cancel()
        return settled

    def _completion_barrier(self):
        future, ack = self.future, self.ack
        completion = []
        def settled():
            if future is None:
                return True
            try:
                if not future.done():
                    return False
                if not ack:
                    return True
                handle = future.result()
                if not handle or not handle.accepted:
                    return True
                if not completion:
                    completion.append(handle.get_result_async())
                return completion[0].done()
            except Exception:
                return False
        return settled

    def reset(self):
        self.cancel();self.attempts=0;self.spent=0.;self.started=None
        self.stage=None;self.reason=None;self.prepared=None

    def note_progress(self, displacement):
        """A successful resume plus real translation starts a new incident.

        Acknowledgement alone cannot replenish the retry budget: a blocked
        robot must not get unlimited plan/accept/fail loops.
        """
        if not self.active and self.stage == 'resumed' and displacement >= .08:
            self.attempts = 0
            self.spent = 0.
            self.stage = 'tracking'

    def _elapsed(self, now):
        end = self.hold_since if self.hold_since is not None else now
        return max(0.,end-self.started) if self.active else 0.

    def status(self, now):
        elapsed=self.spent+self._elapsed(now)
        return dict(active=self.active,stage=self.stage,attempt=self.attempts,
                    max_attempts=self.max_attempts,elapsed_s=elapsed,
                    max_wait_s=self.max_wait,reason=self.reason,localization_hold=self.hold_since is not None)

    def _fail(self, message, now):
        if self.active:self.spent+=self._elapsed(now)
        self.cancel();self.stage='failed';self.reason=message
        return dict(error=message)

    def begin(self, reason, now, scan_stamp):
        if self.active:self.spent+=self._elapsed(now)
        self.cancel();self.reason=reason
        if self.spent>=self.max_wait:
            return self._fail('导航恢复等待累计超过 %.0f 秒；最后原因：%s'%(self.max_wait,reason),now)
        if self.max_attempts is not None and self.attempts>=self.max_attempts:
            return self._fail('导航恢复达到配置的次数上限（%d 次）；最后原因：%s'%(self.max_attempts,reason),now)
        self.attempts+=1;self.active=True;self.started=now
        self.stage='obstacle_wait';self.stage_started=now
        self.scan_stamp=scan_stamp;self.prepared=None
        return dict(waiting=True)

    def follow_prepared(self, prepared, now):
        """Resume the same validated path after the runtime-owned Spin.

        Spin owns its existing bounded deadline; it is not an obstacle retry.
        Preserve the recovery attempt/time budget and late-ack cancellation.
        """
        self.prepared=prepared;self.active=True;self.started=now
        self.stage='follow_ready';self.stage_started=now

    def step(self, now, scan_stamp, allowed=True, localization_hold=False):
        if not self.active:return {}
        if localization_hold:
            if self.hold_since is None:
                self.hold_since=now
                self.hold_barrier=self._completion_barrier()
                self._discard()
                self.stage='obstacle_wait';self.stage_started=now
                self.scan_stamp=scan_stamp;self.prepared=None
            return dict(waiting=True,localization_wait=True)
        if self.hold_since is not None:
            if not self.hold_barrier():
                return dict(waiting=True,localization_wait=True)
            # Charge prior work, never stopped localization waiting. Replan
            # from fresh data instead of accepting a path computed before drift.
            self.started+=max(0.,now-self.hold_since)
            self.hold_since=None;self.hold_barrier=None
            self.stage_started=now;self.scan_stamp=scan_stamp

        if self.spent+now-self.started>=self.max_wait:
            return self._fail('导航恢复等待累计超过 %.0f 秒；最后原因：%s'%(self.max_wait,self.reason),now)
        # Suspend action progress while localization is being checked. The
        # total recovery budget still runs and the caller still sends zero.
        if not allowed:return dict(waiting=True,localization_wait=True)
        try:
            if self.stage=='follow_ready':
                self.future=self.send_follow(self.prepared['path']);self.ack=True
                self.stage='follow_ack';self.stage_started=now
            elif self.stage=='obstacle_wait':
                if now-self.stage_started<1. or scan_stamp<=self.scan_stamp:return dict(waiting=True)
                self.future=self.send_plan();self.ack=True
                self.stage='plan_ack';self.stage_started=now
            elif self.stage in ('plan_ack','plan_result','follow_ack'):
                timeout=5. if self.stage=='plan_result' else 3.
                if now-self.stage_started>=timeout:
                    return self.begin('重规划或控制器响应超时',now,scan_stamp)
                if not self.future.done():return dict(waiting=True)
                value=self.future.result()
                if self.stage=='plan_ack':
                    self.future=None;self.ack=False
                    if not value.accepted:return self.begin('规划器暂时拒绝重规划',now,scan_stamp)
                    self.action=value;self.future=value.get_result_async()
                    self.stage='plan_result';self.stage_started=now
                elif self.stage=='plan_result':
                    self.future=None;self.action=None
                    if value.status!=4:return self.begin('仍未找到通往目标的全局路径',now,scan_stamp)
                    self.prepared=self.prepare_path(value.result.path)
                    if self.needs_alignment and self.needs_alignment(self.prepared):
                        self.spent+=max(0.,now-self.started)
                        self.active=False;self.stage='aligning'
                        return dict(aligning=True,prepared=self.prepared)
                    self.future=self.send_follow(self.prepared['path']);self.ack=True
                    self.stage='follow_ack';self.stage_started=now
                else:
                    self.future=None;self.ack=False
                    if not value.accepted:return self.begin('控制器暂时拒绝恢复路径',now,scan_stamp)
                    self.action=value
                    result=value.get_result_async()
                    self.spent+=max(0.,now-self.started)
                    self.active=False;self.stage='resumed';self.action=None
                    return dict(resumed=True,handle=value,result=result,prepared=self.prepared)
        except Exception as exc:
            return self.begin('重规划检查未通过：'+str(exc),now,scan_stamp)
        return dict(waiting=True)


def begin_blocked_replan(mission,now):
    """Zero first; wait for old action cancellation in the existing recovery."""
    from .live_map import atomic
    atomic(mission.drive_path,dict(kind='move',monotonic=now,
           run_id=mission.run_id,velocity=[0.,0.,0.]))
    mission.arrival_result=mission.result
    if mission.handle:mission.handle.cancel_goal_async()
    mission.handle=None;mission.result=None;mission.last_cmd=None;mission.last_cmd_time=0.
    mission.recovery_kind='obstacle'
    reason='前方路径持续被障碍占用且3秒未前进，停车重新规划'
    mission.event('blocked_path_replan',reason=reason,goal=mission.plan['goal'])
    outcome=mission.recovery.begin(reason,now,mission.local.get('obstacle_scan',{}).get('wall_time',0))
    mission.state.update(state='obstacle_wait',message=reason,recovery=mission.recovery.status(now))
    return outcome
