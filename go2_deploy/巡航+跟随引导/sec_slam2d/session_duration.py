"""Zero duration denotes an explicitly managed navigation session."""

def running(duration, elapsed):
    return duration == 0 or elapsed < duration


def remaining(duration, elapsed):
    return None if duration == 0 else max(0.,duration-elapsed)
