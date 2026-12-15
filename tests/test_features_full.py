"""`Features(axes='full')` must hold everything that is needed to correct a device at a wrong mount.

A device at a wrong mount measures the same movement, but on other axes and with other signs. So its 'full' features,
turned back by a change of columns and signs, must equal the 'basic' features of a device at the expected mount.

The turn back is done here, in `_turn_back`. These tests do not cover how a wrong mount is found.
"""

from datetime import timedelta
from itertools import permutations, product

import numpy as np
import pandas as pd
import pytest

from actimotus.features import Features
from actimotus.settings import FEATURES

SAMPLING_FREQUENCY = 50  # Not the system frequency, so that the resampling is part of the test.

#: The largest allowed difference, in every column and every second. The differences are only float32 rounding.
TOLERANCE = 1e-4

WHOLE = {}
CHUNKS = {'chunking': True, 'size': timedelta(minutes=5), 'overlap': timedelta(minutes=1)}

# (seconds, mean of x, y and z in g, size of the movement in g, steps per second)
POSTURES = [
    (120, (0.97, 0.08, -0.20), 0.0, 1.0),  # stand
    (180, (0.93, 0.06, -0.25), 0.3, 1.8),  # walk
    (120, (0.10, 0.25, -0.95), 0.0, 1.0),  # sit
    (90, (0.90, 0.10, -0.30), 0.7, 2.7),  # run
    (120, (0.30, -0.20, -0.90), 0.0, 1.0),  # lie
    (120, (0.94, -0.10, -0.20), 0.2, 1.5),  # walk slowly
]


def _wrong_mounts() -> list[tuple[str, str, str]]:
    """The 15 wrong mounts, each as the device axes that read the expected x, y and z, for example ('-y', '+x', '+z').

    There are 24 ways to turn a device. The device is flat on the thigh, so its z is never the long axis (the expected
    x). That leaves 16, and one of them is the expected mount.
    """
    mounts = []
    for axes in permutations('xyz'):
        for signs in product('+-', repeat=3):
            mount = tuple(sign + axis for sign, axis in zip(signs, axes))
            is_rotation = np.linalg.det(_rotation(mount)) > 0  # A device cannot become its own mirror image.
            if is_rotation and axes[0] != 'z' and mount != ('+x', '+y', '+z'):
                mounts.append(mount)
    return mounts


def _rotation(mount: tuple[str, str, str]) -> np.ndarray:
    """The matrix that turns raw data of the expected mount to `mount`: turned = raw @ rotation."""
    rotation = np.zeros((3, 3), dtype=np.float32)
    for row, (sign, axis) in enumerate(mount):
        rotation[row, 'xyz'.index(axis)] = float(f'{sign}1')
    return rotation


def _turn_back(full: pd.DataFrame, mount: tuple[str, str, str]) -> pd.DataFrame:
    """The 'basic' features at the expected mount, from the 'full' features of a device at `mount`."""
    x, y, z = (axis for _, axis in mount)
    sign_x, sign_y, sign_z = (1 if sign == '+' else -1 for sign, _ in mount)
    xz = f'sum_dot_{x}{z}' if f'sum_dot_{x}{z}' in full else f'sum_dot_{z}{x}'

    return pd.DataFrame(
        {
            'x': sign_x * full[x],
            'y': sign_y * full[y],
            'z': sign_z * full[z],
            'sd_x': full[f'sd_{x}'],
            'sd_y': full[f'sd_{y}'],
            'sd_z': full[f'sd_{z}'],
            'sum_x': sign_x * full[f'sum_{x}'],
            'sum_z': sign_z * full[f'sum_{z}'],
            'sq_sum_x': full[f'sq_sum_{x}'],
            'sq_sum_z': full[f'sq_sum_{z}'],
            'sum_dot_xz': sign_x * sign_z * full[xz],
            'hl_ratio_z': full[f'hl_ratio_{z}'],
            'walk_feature_x': full[f'walk_feature_{x}'],
            'run_feature_x': full[f'run_feature_{x}'],
            'sf': full['sf'],
        }
    )


def _raw() -> pd.DataFrame:
    """Thigh-like data at the expected mount. Each axis moves in its own way, so that a mixed-up axis shows."""
    rng = np.random.default_rng(0)
    parts = []
    for seconds, mean, size, steps in POSTURES:
        stride = np.pi * steps * np.arange(seconds * SAMPLING_FREQUENCY) / SAMPLING_FREQUENCY
        movement = np.column_stack(
            [
                np.sin(2 * stride) + 0.3 * np.sin(stride),
                0.5 * np.sin(stride + 0.4),
                0.7 * np.sin(2 * stride + 0.6) + 0.4 * np.sin(stride),
            ]
        )
        parts.append(mean + size * movement + 0.01 * rng.standard_normal(movement.shape))

    data = np.concatenate(parts).astype(np.float32)
    index = pd.date_range('2026-01-01', periods=len(data), freq=pd.Timedelta(seconds=1 / SAMPLING_FREQUENCY))
    return pd.DataFrame(data, columns=['acc_x', 'acc_y', 'acc_z'], index=index)


def _features(raw: pd.DataFrame, **options) -> pd.DataFrame:
    return Features(calibrate=False, **options).compute(raw.copy())


def test_there_are_15_wrong_mounts():
    assert len(set(_wrong_mounts())) == 15


@pytest.mark.parametrize('options', [WHOLE, CHUNKS], ids=['whole', 'chunks'])
@pytest.mark.parametrize('mount', _wrong_mounts(), ids=','.join)
def test_full_features_of_a_wrong_mount_turn_back_to_the_expected_mount(mount, options):
    raw = _raw()
    turned = pd.DataFrame(raw.to_numpy() @ _rotation(mount), columns=raw.columns, index=raw.index)
    assert turned.dtypes.eq(np.float32).all()  # The same precision as `raw`, or still seconds get other step rates.

    expected = _features(raw, **options)
    back = _turn_back(_features(turned, axes='full', **options), mount)

    pd.testing.assert_frame_equal(back[FEATURES], expected, check_dtype=False, rtol=0, atol=TOLERANCE)


@pytest.mark.parametrize('options', [WHOLE, CHUNKS], ids=['whole', 'chunks'])
def test_full_adds_columns_and_does_not_change_the_basic_ones(options):
    raw = _raw()
    basic = _features(raw, **options)
    full = _features(raw, axes='full', **options)

    assert list(basic.columns) == FEATURES
    assert set(full.columns) - set(FEATURES) == {
        'sum_y',
        'sq_sum_y',
        'sum_dot_xy',
        'sum_dot_yz',
        'hl_ratio_x',
        'hl_ratio_y',
        'walk_feature_y',
        'run_feature_y',
    }
    pd.testing.assert_frame_equal(full[FEATURES], basic, check_exact=True)


def test_basic_is_the_default():
    assert Features().axes == 'basic'


@pytest.mark.parametrize('axes', ['FULL', 'Full'])
def test_axes_can_be_upper_case(axes):
    assert Features(axes=axes).axes == 'full'


@pytest.mark.parametrize('axes', ['all', '', None, True])
def test_unknown_axes_are_refused(axes):
    with pytest.raises(ValueError, match="axes must be 'basic' or 'full'"):
        Features(axes=axes)
