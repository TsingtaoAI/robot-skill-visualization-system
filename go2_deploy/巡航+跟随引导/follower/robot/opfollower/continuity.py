"""One elapsed-time tracking epoch rule; no retry counts or stacked votes."""
class TrackingEpoch:
    def __init__(self,hold_s=2.):
        self.hold_s=hold_s;self.last_capture=None;self.last_sequence=None

    def accept(self,capture,sequence):
        reset=self.last_capture is not None and (
            capture-self.last_capture>self.hold_s or sequence<=self.last_sequence)
        self.last_capture=capture;self.last_sequence=sequence
        return reset
