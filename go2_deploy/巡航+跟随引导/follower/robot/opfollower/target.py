"""Explicit target selection over tracker output. Never chooses another ID on loss."""
import math


class TargetSelection:
    def __init__(self,memory_s=2.):
        self.memory_s=memory_s;self.selected=None;self.last_seen=None;self.last_sequence=None

    def select(self,track_id,tracks):
        if type(track_id) is not int:raise ValueError('Track ID must be an integer')
        visible=[t for t in tracks if t['id']==track_id and t.get('observed',True)]
        if len(visible)!=1:raise ValueError('Select a currently observed person')
        self.selected=track_id;self.last_seen=None

    def clear(self):
        self.selected=self.last_seen=None

    def update(self,tracks,stamp,sequence):
        if not math.isfinite(stamp) or (self.last_sequence is not None and sequence<=self.last_sequence):
            raise ValueError('Frames must advance')
        self.last_sequence=sequence
        if self.selected is None:return dict(state='unselected',id=None,measurement=None)
        found=[t for t in tracks if t['id']==self.selected and t.get('observed',True)]
        if len(found)==1:
            self.last_seen=stamp
            return dict(state='visible',id=self.selected,measurement=found[0])
        age=None if self.last_seen is None else stamp-self.last_seen
        return dict(state='temporarily_missing' if age is not None and 0<=age<=self.memory_s else 'lost',
                    id=self.selected,measurement=None,missing_s=age)
