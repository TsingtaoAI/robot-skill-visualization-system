"""Conservative camera request-time bounds, without synchronized wall clocks."""
import collections
import math

class CameraAge:
    def __init__(self):
        self.samples=collections.deque(maxlen=128)
        self.previous=None

    def bound(self,sent,received,requested):
        elapsed=received-sent
        if requested is None:return elapsed
        if (type(requested) not in (float,int) or not math.isfinite(requested)
                or requested<=0 or elapsed<0):raise RuntimeError('Invalid camera timestamp')
        if self.previous is not None and requested<=self.previous:
            raise RuntimeError('Camera request clock did not advance')
        self.previous=requested
        while self.samples and sent-self.samples[0][0]>10.:self.samples.popleft()
        # Remote receipt minus local send is an UPPER bound on clock offset.
        # Its minimum bounds acquisition age from ABOVE, even for asymmetric links.
        self.samples.append((sent,requested-sent))
        upper=min(x[1] for x in self.samples)
        # 20 ms covers relative clock slew over the bounded ten-second history.
        age=received-requested+upper+.020
        if age<0:raise RuntimeError('Camera clock bound became inconsistent')
        return min(elapsed,age)
