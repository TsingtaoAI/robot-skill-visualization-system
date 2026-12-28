"""One-second supervised actuator response probe, separate from following.

No depth calibration is inferred here. An operator must confirm clear space
and stand at least 2.5 m away. The shared runner retains the motion watchdog,
target freshness and 0.30 m command/travel budget. Never used by the workbench.
"""
from .trial import TrialPolicy,finite


class ForwardResponsePolicy(TrialPolicy):
    def __init__(self,session,target_id,speed):
        super().__init__(session,target_id)
        if not finite(speed) or not .2<=speed<=.3:
            raise ValueError('Forward response probe requires 0.20–0.30 m/s')
        self.speed=speed;self.reason='ready'

    def command(self,state,now):
        observation=self.observation(state,now)
        if observation is None:
            self.reason='target_temporarily_missing';return self.hold()
        _,_,offset=observation
        if abs(offset)>.10:
            self.reason='probe_target_not_centered';return self.hold()
        self.reason='forward_response_probe'
        return [self.speed,0.,0.]
