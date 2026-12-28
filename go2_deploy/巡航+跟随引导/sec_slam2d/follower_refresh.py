"""Nonblocking action refresh while the coordinator keeps renewing zero speed."""


class FollowerRefresh:
    def __init__(self, handle, result, send, now):
        self.send=send;self.started=now;self.handle=None;self.arm_until=None
        if handle is not None and not (result is not None and result.done()):
            self.phase='cancel';self.future=handle.cancel_goal_async()
        else:
            self.phase='send';self.future=send()

    def step(self, now):
        if now-self.started > 3.:
            return dict(error='ICP 修正后控制器刷新超过 3 秒，已停车')
        if self.phase=='arming':
            return dict(ready=now>=self.arm_until,handle=self.handle,phase='arming')
        if not self.future.done():
            return dict(ready=False,phase=self.phase)
        try:value=self.future.result()
        except Exception as exc:return dict(error='ICP 修正后控制器刷新失败：'+str(exc))
        if self.phase=='cancel':
            self.future=self.send();self.phase='send';return dict(ready=False,phase='send')
        if not value.accepted:
            return dict(error='ICP 修正后控制器拒绝重新接收路径')
        self.handle=value;self.phase='arming';self.arm_until=now+.25
        return dict(ready=False,phase='arming')

    def cancel(self):
        def stop_handle(future):
            try:
                handle=future.result()
                if handle.accepted:handle.cancel_goal_async()
            except Exception:pass
        if self.handle is not None:
            self.handle.cancel_goal_async()
        elif self.phase=='send':
            self.future.add_done_callback(stop_handle)
