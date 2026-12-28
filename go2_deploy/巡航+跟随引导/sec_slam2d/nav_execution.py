"""Ownership of an explicitly accepted run; never starts or restores motion."""
from .nav_checks import lease_status
from .onboard_guest import local_contract

REVISION = 'onboard_navigation_owner_20261030'


def execution_for(run_id, guidance=None):
    # Keep the legacy remote guest permit intact. Only locally observed guests
    # can escort without the workstation; ordinary navigation needs no guest.
    remote_guest = bool(guidance and guidance.get('requires_guest') is not False
                        and not local_contract(guidance, run_id))
    return dict(policy=REVISION, run_id=run_id,
                owner='remote_guest' if remote_guest else 'onboard',
                remote_heartbeat_required=remote_guest)


def execution_heartbeat(execution, run_id, lease):
    try:
        link = lease_status(lease, run_id)
    except (AttributeError, TypeError, ValueError):
        link = dict(valid=False, run_matches=False, reason='invalid_remote_lease')
    local = bool(run_id and execution and execution.get('run_id') == run_id
                 and execution.get('owner') == 'onboard')
    if local:
        return dict(valid=True, source='onboard_task', run_matches=True,
                    remote_heartbeat_required=False, remote_link=link)
    return dict(link, source='remote_lease', remote_heartbeat_required=True)
