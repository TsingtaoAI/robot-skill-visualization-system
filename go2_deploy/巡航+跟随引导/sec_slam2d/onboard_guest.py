"""One local guest-evidence contract and one Nav2 pause/resume owner."""
import json
import math
import time
from pathlib import Path
from sec_common.guidance_policy import OBSERVATION_SECONDS

RUNTIME = Path('/home/unitree/nav_thesis_sec/person_runtime')


def read_evidence(root=RUNTIME):
    try:
        value=json.loads((root/'guest_evidence.json').read_text())
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError):return {}


def check(binding, evidence, now):
    same=(isinstance(binding,dict) and binding.get('session')==evidence.get('session')
          and binding.get('target_key')==evidence.get('target_key'))
    updated,until=evidence.get('updated'),evidence.get('valid_until')
    fresh=(type(updated) in (int,float) and math.isfinite(updated) and 0<=now-updated<OBSERVATION_SECONDS)
    permitted=(same and fresh and evidence.get('camera_active') is True
               and isinstance(evidence.get('approved_track'),str)
               and type(until) in (int,float) and math.isfinite(until)
               and 0<until-now<=OBSERVATION_SECONDS)
    return bool(permitted)


def validate_start(binding, now=None, root=RUNTIME):
    """Bind the task to an already approved guest, not to one camera frame.

    Current visibility/range is owned solely by check()/update() and the motor
    gate. Losing a frame while a start request travels must enter guest_wait,
    rather than destroy the route with a terminal start error.
    """
    if not isinstance(binding,dict) or set(binding) != {'session','target_key'}:
        raise ValueError('机载客人绑定无效')
    evidence=read_evidence(root)
    if (not evidence.get('session') or not evidence.get('target_key')
            or binding['session']!=evidence['session']
            or binding['target_key']!=evidence['target_key']):
        raise ValueError('机载客人绑定已取消或变化，保持停车')
    return dict(session=binding['session'],target_key=list(binding['target_key']))


def local_contract(contract, run_id):
    return bool(contract and contract.get('run_id')==run_id and contract.get('requires_guest') is True
                and isinstance(contract.get('onboard_guest'),dict))


def local_permitted(contract, now, root=RUNTIME):
    evidence=read_evidence(root)
    return check(contract.get('onboard_guest'),evidence,time.monotonic())


def update(mission, now, stop, root=RUNTIME):
    """Called only by the existing navigation loop; never creates a run."""
    from .live_map import atomic
    contract=mission.guidance_contract
    binding=contract['onboard_guest']
    evidence=read_evidence(root)
    now=time.monotonic()  # Sample after atomic file read, avoiding a future-write race.
    # Keeps the independent camera owner running even without a preview client.
    atomic(root/'guidance_owner.json',dict(session=binding['session'],run_id=mission.run_id,updated=now))
    valid=check(binding,evidence,now)
    mission.state['guest_supervision']=dict(owner='onboard',allowed=valid,
        distance_m=evidence.get('distance_m'),reason=evidence.get('reason'),
        source_frame=evidence.get('source_frame'))
    pause=getattr(mission,'guest_pause',None)
    if valid and pause is None:
        mission.guidance_armed=True
        return False
    atomic(mission.drive_path,dict(kind='move',monotonic=now,run_id=mission.run_id,velocity=[0.,0.,0.]))
    if pause is None:
        barriers=[mission.recovery._completion_barrier()]
        for result in (mission.result,mission.arrival_result,mission.correction_result):
            if result is not None:barriers.append(result.done)
        if getattr(mission,'correction_barrier',None):barriers.append(mission.correction_barrier)
        if mission.terminal_spin is not None:
            spin=mission.terminal_spin
            spin.cancel();barriers.append(spin._action_stopped)
            mission.terminal_spin=None
        if mission.handle is not None:mission.handle.cancel_goal_async()
        mission.recovery.cancel()
        mission.handle=mission.result=mission.arrival=mission.arrival_result=None
        mission.last_cmd=None;mission.last_cmd_time=0.
        mission.position_latched=False
        mission.motion_progress.reset();mission.endpoint_review.reset();mission.correction_review.reset()
        mission.localization_pause.reset()
        mission.correction_result=mission.correction_barrier=None
        pause=dict(started=now,barriers=barriers)
        mission.guest_pause=pause
        mission.event('onboard_guest_wait',reason=evidence.get('reason'),goal=mission.plan['goal'])
    if now-pause['started']>=120.:
        stop('客人观测持续不可用超过120秒，已结束本次引导','error')
        return True
    if valid and all(ready() for ready in pause['barriers']):
        mission.guest_pause=None
        mission.recovery.reset();mission.recovery_kind='guest'
        outcome=mission.recovery.begin('机载已重新观测到客人，继续原引导目标',now,
            mission.local.get('obstacle_scan',{}).get('wall_time',0))
        if outcome.get('error'):stop(outcome['error'],'error')
        else:
            mission.state.update(state='controller_resume',message='客人已恢复，Nav2 继续原引导任务')
            mission.event('onboard_guest_resumed',goal=mission.plan['goal'])
    else:
        mission.state.update(state='guest_wait',message=evidence.get('reason') or '等待机载客人观测；原任务保留')
    return True
