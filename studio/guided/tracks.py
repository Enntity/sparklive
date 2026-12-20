# SPDX-License-Identifier: Apache-2.0
"""Generate quiet, independent movements at portrait scale. No recorded trajectories."""

import numpy as np


def presence(index, t, variant):
    """Author a new performance per portrait. Timings are seconds, angles are degrees."""
    rng = np.random.default_rng([variant, index])

    def pulse(center, rise, fall):
        width = np.where(t < center, rise, fall)
        return np.exp(-0.5 * ((t - center) / width) ** 2)

    # Relative timing matters. A change of attention can lead or follow
    # a shift in balance. Neither has to coincide with the breath.
    breath, weight, focus, turn, tilt, side = (
        (2.35, 1.28, 2.83, 4.8, 2.1, 1),
        (1.65, 2.25, 1.03, 7.7, 1.4, -1),
        (2.8, 1.09, 1.98, 2.6, 3.4, -1),
        (1.47, 1.85, 3.32, 5.8, 2.5, 1),
    )[index]
    breath, weight, focus = np.array([breath, weight, focus]) + rng.uniform(-0.21, 0.21, 3)
    turn *= rng.uniform(0.85, 1.13)
    tilt *= rng.uniform(0.78, 1.19)
    balance = pulse(weight, 0.52, 0.92)
    correction = pulse(weight + 1.38, 0.39, 0.54)
    attention = pulse(focus, 0.34, 0.48)
    inhale = pulse(breath, rng.uniform(0.54, 0.83), rng.uniform(0.72, 1.12))
    drift = pulse(3.72, 0.36, 0.3)
    pitch = -rng.uniform(1.3, 2.55) * pulse(breath - 0.31, 0.38, 0.66) + 1.1 * drift + 0.66 * balance
    yaw = side * (turn * attention - 0.9 * balance - 0.67 * drift)
    roll = side * (tilt * pulse(weight + 0.29, 0.44, 0.77) - 1.3 * correction)
    lift = rng.uniform(4.1, 6.0) * inhale - 0.55 * drift
    shift = side * (rng.uniform(4.5, 5.9) * balance - 1.85 * correction + 1.1 * drift)
    lean = side * (0.96 * balance - 1.31 * pulse(breath + 0.16, 0.39, 0.57))
    neck = side * (0.84 * balance - 1.05 * attention + 0.83 * correction)
    chin = 1.44 * pulse(weight + 0.62, 0.51, 0.76) - 0.46 * correction
    # Keep combined head translation and rotation within a quiet listening
    # range. When the gaze opposes the weight shift, the excursions add up.
    extent = np.ptp(shift + neck - 0.53 * yaw)
    gain = min(1.0, 6.65 / max(extent, 1.0))
    keys = np.column_stack([pitch, gain * yaw, roll, lift, gain * shift, lean, gain * neck, chin])
    # Land before the codec blend, avoiding a long pause at rest.
    ease = np.clip(np.minimum(t, t[-1] - t) / 0.78, 0, 1)
    return keys * (ease**2 * (3 - 2 * ease))[:, None]
