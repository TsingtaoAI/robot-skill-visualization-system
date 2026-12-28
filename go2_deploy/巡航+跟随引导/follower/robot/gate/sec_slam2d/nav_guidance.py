"""Optional guest permit, bound to one run; ordinary navigation is unaffected.

Expiry is in robot monotonic time, translated by the existing lease relay.
No automatic restart: loss terminates this run through the normal stop path.
"""
import json
import math
import re
from sec_common.guidance_policy import OBSERVATION_SECONDS


def valid_id(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{32}', value) is not None


def owns_stop(request, run_id, guidance_id):
    return (bool(run_id) and valid_id(guidance_id) and request.get('guidance_id')==guidance_id
            and request.get('run_id') in (None,run_id))


def permitted(contract, lease, run_id, now):
    if not contract or contract.get('run_id') != run_id:
        return False
    if contract.get('requires_guest') is False:
        return valid_id(contract.get('guidance_id'))
    deadline = lease.get('guidance_until')
    return (valid_id(contract.get('guidance_id'))
            and lease.get('run_id') == run_id
            and lease.get('guidance_id') == contract['guidance_id']
            and type(deadline) in (int, float) and math.isfinite(deadline)
            and 0 < deadline - now <= OBSERVATION_SECONDS)


def read(root, name):
    try:
        result = json.loads((root / name).read_text())
        return result if isinstance(result, dict) else {}
    except (OSError, ValueError):
        return {}


def gate_allowed(root, run_id, now):
    contract = read(root, 'guidance_run.json')
    if (root / 'guidance_run.json').exists() and not contract:
        try:
            if json.loads((root / 'guidance_run.json').read_text()) != {}:
                return False
        except (OSError, ValueError):
            return False
    # A contract from an older run never imposes requirements on a normal run.
    if contract.get('run_id') != run_id:
        return True
    from .onboard_guest import local_contract, local_permitted
    if local_contract(contract,run_id):return local_permitted(contract,now)
    return permitted(contract, read(root, 'lease.json'), run_id, now)


def update(mission, now, stop):
    contract = getattr(mission, 'guidance_contract', None)
    if not mission.state['motion_enabled'] or not contract:
        return False
    from .onboard_guest import local_contract, update as update_local
    if local_contract(contract,mission.run_id):return update_local(mission,now,stop)
    from .live_map import atomic
    lease = read(mission.root, 'lease.json')
    valid = permitted(contract, lease, mission.run_id, now)
    if valid:
        # The person service owns observation confirmation. Only validate the
        # current run-bound deadline here; do not repeat its dwell timer.
        mission.guidance_armed = True
        return False
    atomic(mission.drive_path, dict(kind='stop', monotonic=now))
    if not mission.guidance_armed and now - contract['created'] < 4:
        mission.state['message'] = '等待本次引导的有效人物许可，保持停车'
        return True
    stop('后方客人、距离或跟随监督暂不可用，已停车', 'guidance_wait')
    return True
