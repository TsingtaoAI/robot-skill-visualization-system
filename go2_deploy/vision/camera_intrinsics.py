"""Go2 front camera intrinsics helpers.

Sim `depth_camera` in go2.xml uses fovy=62° (D435i 4:3 note).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class CameraIntrinsics:
    width: int
    height: int
    fovy_deg: float = 62.0

    @property
    def fy(self) -> float:
        return 0.5 * self.height / math.tan(math.radians(self.fovy_deg) * 0.5)

    @property
    def fx(self) -> float:
        return self.fy

    @property
    def hfov_rad(self) -> float:
        """Horizontal FOV (rad) with fx=fy."""
        return 2.0 * math.atan(
            math.tan(math.radians(self.fovy_deg) * 0.5)
            * (float(self.width) / max(1.0, float(self.height)))
        )

    @property
    def vfov_rad(self) -> float:
        return math.radians(self.fovy_deg)

    @property
    def cx(self) -> float:
        return 0.5 * self.width

    @property
    def cy(self) -> float:
        return 0.5 * self.height

    def bearing_from_u(self, u_px: float) -> float:
        """Angle (rad) of ray through pixel u vs optical axis. + = right of center."""
        return math.atan2(u_px - self.cx, self.fx)

    def bearing_from_norm_x(self, x_n: float) -> float:
        return self.bearing_from_u(x_n * self.width)
