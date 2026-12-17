"""Hardcoded two-link kinematics for the face-centering robot's Z arm."""

from __future__ import annotations

import math

L1 = 0.13  # shoulder / ID3, longer link [m]
L2 = 0.11  # elbow / ID2, shorter link [m]

# |sin(theta2)| below this means the arm is too close to full extension/fold
# and the Jacobian inverse would explode.
SINGULAR_SIN_EPS = 1e-3


def forward(theta1: float, theta2: float) -> tuple[float, float]:
    """Return (reach along +Z, height) for shoulder/elbow angles in radians.

    theta1 is measured from horizontal +Z, positive upwards; theta2 is relative
    to link 1, positive in the same direction.
    """
    theta12 = theta1 + theta2
    reach = L1 * math.cos(theta1) + L2 * math.cos(theta12)
    height = L1 * math.sin(theta1) + L2 * math.sin(theta12)
    return reach, height


def jacobian(
    theta1: float, theta2: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return J = d(reach, height) / d(theta1, theta2)."""
    s1 = math.sin(theta1)
    c1 = math.cos(theta1)
    s12 = math.sin(theta1 + theta2)
    c12 = math.cos(theta1 + theta2)
    return (
        (-L1 * s1 - L2 * s12, -L2 * s12),
        (L1 * c1 + L2 * c12, L2 * c12),
    )


def determinant(theta1: float, theta2: float) -> float:
    """Return det(J) = L1 * L2 * sin(theta2)."""
    return L1 * L2 * math.sin(theta2)


def differential_step(
    theta1: float,
    theta2: float,
    d_reach: float,
    d_height: float = 0.0,
) -> tuple[float, float] | None:
    """Solve J(theta) * dtheta = [d_reach, d_height] for a small task step.

    Returns ``None`` when the elbow is too close to full extension or fold
    (``|sin(theta2)| < SINGULAR_SIN_EPS``) and the inverse is ill-conditioned.
    """
    sin_theta2 = math.sin(theta2)
    if abs(sin_theta2) < SINGULAR_SIN_EPS:
        return None
    (a, b), (c, d) = jacobian(theta1, theta2)
    det = L1 * L2 * sin_theta2  # analytic det(J); avoids cancellation
    dtheta1 = (d * d_reach - b * d_height) / det
    dtheta2 = (-c * d_reach + a * d_height) / det
    return dtheta1, dtheta2


def authority_mm_per_deg(theta1: float, theta2: float) -> float:
    """Reach change along +Z (mm) per degree of elbow at constant height."""
    denom = L1 * math.cos(theta1) + L2 * math.cos(theta1 + theta2)
    if abs(denom) < 1e-9:
        return 0.0
    return abs(L1 * L2 * math.sin(theta2) / denom) * (math.pi / 180.0) * 1000.0


def wrap_angle(angle: float) -> float:
    """Return an equivalent angle in [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi
