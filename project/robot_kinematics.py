"""Hardcoded two-link kinematics for the face-centering robot's Z arm."""

from __future__ import annotations

import math

L1 = 0.13  # shoulder / ID3, longer link [m]
L2 = 0.11  # elbow / ID2, shorter link [m]


def forward(theta1: float, theta2: float) -> tuple[float, float]:
    """Return (reach along +Z, height) for shoulder/elbow angles in radians.

    theta1 is measured from horizontal +Z, positive upwards; theta2 is relative
    to link 1, positive in the same direction.
    """
    theta12 = theta1 + theta2
    reach = L1 * math.cos(theta1) + L2 * math.cos(theta12)
    height = L1 * math.sin(theta1) + L2 * math.sin(theta12)
    return reach, height


def wrap_angle(angle: float) -> float:
    """Return an equivalent angle in [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def inverse_at_height(
    reach: float,
    height: float,
    current: tuple[float, float],
) -> tuple[float, float] | None:
    """Solve IK at a requested (reach, height), choosing the nearest branch.

    Returns ``None`` when the point is outside the two-link workspace. The
    solution is shifted by full turns when useful so its angles remain near
    ``current``.
    """
    radius_sq = reach * reach + height * height
    cos_theta2 = (radius_sq - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if cos_theta2 < -1.0 - 1e-10 or cos_theta2 > 1.0 + 1e-10:
        return None
    cos_theta2 = max(-1.0, min(1.0, cos_theta2))

    candidates = []
    for theta2 in (math.acos(cos_theta2), -math.acos(cos_theta2)):
        theta1 = math.atan2(height, reach) - math.atan2(
            L2 * math.sin(theta2),
            L1 + L2 * math.cos(theta2),
        )
        theta1 += 2 * math.pi * round((current[0] - theta1) / (2 * math.pi))
        theta2 += 2 * math.pi * round((current[1] - theta2) / (2 * math.pi))
        candidates.append((theta1, theta2))

    return min(
        candidates,
        key=lambda q: sum(wrap_angle(q[i] - current[i]) ** 2 for i in range(2)),
    )
