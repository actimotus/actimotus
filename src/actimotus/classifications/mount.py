"""Finds how the device is mounted on the thigh: as expected, upside down, inside out, or both.

The data is cut into windows of 15 minutes. Each window gives evidence for two questions, from the mean acceleration of
its worn seconds:

    Upside down?  In walking, gravity runs along the thigh, so x must be positive.
    Inside out?   When the thigh is tilted (mostly sitting), gravity runs through its front, so z must be negative.
                  And in walking, x and z must rise and fall together.

One window can be wrong. So the answer of a window comes from all windows, with a price for each change of the mount: a
device rarely changes its mount, and most often it does so when it was off the body.
"""

import numpy as np
import pandas as pd

EXPECTED = 0
UPSIDE_DOWN = 1
INSIDE_OUT = 2  # Upside down and inside out together is 3, the sum of the two.
UNDECIDED = -1

PRIOR_SECONDS = 5.0  # Added to both sides of each count, so that a few seconds are weak evidence.
MIN_WALK_SECONDS = 30  # A window with less walking says nothing about x and z rising and falling together.
MIN_WORN_SECONDS = 300  # A window with less wear counts as not worn. So a window cannot be shorter than this.


def find_mount(
    df: pd.DataFrame,
    non_wear: pd.Series,
    window: int,
    inclination_angle: float,
    movement_threshold: float,
    run_threshold: float,
    change_chance: float,
    change_chance_after_non_wear: float,
    certainty: float,
) -> pd.Series:
    """Finds the mount of a thigh device for each second.

    Args:
        df: The thigh features, one row per second, before any rotation. Only `x`, `y`, `z` and `sd_x` are used.
        non_wear: `True` for each second of `df` when the device was off the body.
        window: The length of a window in seconds, 300 or more.
        inclination_angle: The thigh is upright below this angle from vertical, and tilted above it, in degrees.
        movement_threshold: Only seconds with `sd_x` above this give evidence.
        run_threshold: Upright seconds with `sd_x` above this are running and give no evidence.
        change_chance: The chance that the mount changes from one window to the next.
        change_chance_after_non_wear: The same for the first worn window after a window that was not worn.
        certainty: The mount of a window is undecided below this, from 0 to 1.

    Returns:
        The mount of each second: 0 expected, 1 upside down, 2 inside out, 3 both, -1 undecided, `<NA>` non-wear.
        All worn seconds of a window have the same mount.
    """
    if window < MIN_WORN_SECONDS:
        raise ValueError(f'The orientation window must be {MIN_WORN_SECONDS} seconds or more, not {window}.')

    worn = ~non_wear.to_numpy(dtype=bool)
    x, y, z, sd_x = (df[column].to_numpy() for column in ('x', 'y', 'z', 'sd_x'))

    number = df.index.as_unit('ns').asi8 // (window * 10**9)  # type: ignore
    number = number - number[0]  # The number of the window of each second: 0, 0, ..., 1, 1, ...
    windows = int(number[-1]) + 1

    with np.errstate(invalid='ignore', divide='ignore'):
        along = np.abs(x) / np.sqrt(x**2 + y**2 + z**2)  # The share of gravity along the thigh, with no sign.
    limit = float(np.cos(np.radians(inclination_angle)))
    walk = worn & (along >= limit) & (sd_x > movement_threshold) & (sd_x < run_threshold)
    tilt = worn & (along < limit) & (sd_x > movement_threshold)

    def seconds(mask: np.ndarray) -> np.ndarray:
        return np.bincount(number[mask], minlength=windows)

    x_expected = _chance_from_seconds(seconds(walk & (x > 0)), seconds(walk & (x < 0)))
    z_expected = _combine(
        _chance_from_seconds(seconds(tilt & (z < 0)), seconds(tilt & (z > 0))),
        _chance_from_walking(x[walk], z[walk], number[walk], windows),
    )

    change = _change_chances(seconds(worn), change_chance, change_chance_after_non_wear)
    upside_down = _reversed_chance(x_expected, change)
    inside_out = _reversed_chance(z_expected, change)
    sure = np.maximum(upside_down, 1 - upside_down) * np.maximum(inside_out, 1 - inside_out)

    mount = UPSIDE_DOWN * (upside_down > 0.5) + INSIDE_OUT * (inside_out > 0.5)
    mount = np.where(sure < certainty, UNDECIDED, mount)

    return pd.Series(mount[number], index=df.index, name='mount', dtype='Int8').where(worn)


def _chance_from_seconds(expected: np.ndarray, reversed_: np.ndarray) -> np.ndarray:
    """The chance that an axis is as expected, from the seconds for it and against it. No seconds give 0.5."""
    return (expected + PRIOR_SECONDS) / (expected + reversed_ + 2 * PRIOR_SECONDS)


def _chance_from_walking(x: np.ndarray, z: np.ndarray, number: np.ndarray, windows: int) -> np.ndarray:
    """The chance that z is as expected, from the correlation of x and z over the walking seconds of each window.

    At the expected mount, x and z rise and fall together. The sign of the mean x takes out an upside-down device.
    """
    x, z = x.astype(float), z.astype(float)
    count = np.bincount(number, minlength=windows)

    def mean(values: np.ndarray) -> np.ndarray:
        return np.bincount(number, weights=values, minlength=windows) / count

    with np.errstate(invalid='ignore', divide='ignore'):
        mean_x, mean_z = mean(x), mean(z)
        covariance = mean(x * z) - mean_x * mean_z
        variance_x = mean(x * x) - mean_x**2
        variance_z = mean(z * z) - mean_z**2
        correlation = covariance / np.sqrt(variance_x * variance_z) * np.sign(mean_x)

    correlation[(count < MIN_WALK_SECONDS) | ~np.isfinite(correlation)] = 0.0

    return (1 + np.clip(correlation, -0.99, 0.99)) / 2


def _combine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """One chance from two independent pieces of evidence for the same question."""
    return a * b / (a * b + (1 - a) * (1 - b))


def _change_chances(worn_seconds: np.ndarray, usual: float, after_non_wear: float) -> np.ndarray:
    """The chance that the mount changes between each window and the window before it."""
    worn = worn_seconds >= MIN_WORN_SECONDS
    returns = np.append(False, ~worn[:-1] & worn[1:])

    return np.where(returns, after_non_wear, usual)


def _reversed_chance(expected: np.ndarray, change: np.ndarray) -> np.ndarray:
    """The chance that an axis is reversed in each window, from the evidence of all windows.

    This is the forward-backward algorithm with two states, expected and reversed. The square root makes the evidence
    of a window weaker, because the seconds of a window are alike and so are not independent evidence.
    """
    evidence = np.sqrt(np.column_stack([expected, 1 - expected]))
    windows = len(evidence)

    forward = np.empty((windows, 2))  # From the first window up to each window.
    forward[0] = evidence[0] / evidence[0].sum()
    for i in range(1, windows):
        previous = forward[i - 1]
        forward[i] = (previous * (1 - change[i]) + previous[::-1] * change[i]) * evidence[i]
        forward[i] /= forward[i].sum()

    backward = np.ones((windows, 2))  # From the last window back to each window.
    for i in range(windows - 2, -1, -1):
        following = backward[i + 1] * evidence[i + 1]
        backward[i] = following * (1 - change[i + 1]) + following[::-1] * change[i + 1]
        backward[i] /= backward[i].sum()

    both = forward * backward

    return both[:, 1] / both.sum(axis=1)
