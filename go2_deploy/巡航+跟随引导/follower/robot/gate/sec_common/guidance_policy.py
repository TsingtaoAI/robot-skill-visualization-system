"""Shared observation budget and reduced escort speed; no device interfaces."""
OBSERVATION_SECONDS = 1.0
START_CONFIRM_SECONDS = .5
GUEST_LINEAR_MPS = .6
SHORT_MISS_SECONDS = .6


def guest_speed_profile(profile, requires_guest):
    value = dict(profile)
    if requires_guest:
        value['linear_mps'] = min(value['linear_mps'], GUEST_LINEAR_MPS)
    return value
