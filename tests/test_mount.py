"""`find_mount` must name the mount of a thigh device, and must say "undecided" when the data does not show it."""

import numpy as np
import pandas as pd
import pytest

from actimotus.classifications.mount import find_mount
from actimotus.settings import CONFIG, LEGACY_CONFIG

SETTINGS = CONFIG['thigh']['orientation']
WINDOW = SETTINGS['window']

#: The signs of x, y and z of a device at each mount, against the expected mount.
SIGNS = {0: (1, 1, 1), 1: (-1, -1, 1), 2: (1, -1, -1), 3: (-1, 1, -1)}


def _active(windows: int) -> pd.DataFrame:
    """Windows with 5 minutes of walking and 10 minutes of sitting with some movement, at the expected mount."""
    rng = np.random.default_rng(0)
    seconds = windows * WINDOW
    walking = np.arange(seconds) % WINDOW < 300
    step = rng.normal(0, 0.05, seconds)  # In walking, x and z rise and fall together.
    return _frame(
        x=np.where(walking, 0.93 + step, 0.10),
        y=np.full(seconds, 0.05),
        z=np.where(walking, -0.25 + step, -0.95),
        sd_x=np.where(walking, 0.3, 0.1),
    )


def _still(windows: int) -> pd.DataFrame:
    """Windows of lying still. The device is worn, but nothing shows its mount."""
    seconds = windows * WINDOW
    return _frame(x=np.zeros(seconds), y=np.full(seconds, 0.6), z=np.full(seconds, -0.8), sd_x=np.full(seconds, 0.02))


def _frame(**columns: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(columns).astype(np.float32)


def _join(*parts: pd.DataFrame) -> pd.DataFrame:
    df = pd.concat(parts)
    df.index = pd.date_range('2026-01-01', periods=len(df), freq='1s', name='datetime')
    return df


def _turn(df: pd.DataFrame, mount: int) -> pd.DataFrame:
    return df.assign(**{axis: sign * df[axis] for axis, sign in zip('xyz', SIGNS[mount])})


def _worn(df: pd.DataFrame) -> pd.Series:
    return pd.Series(False, index=df.index, name='non-wear')


@pytest.mark.parametrize('mount', SIGNS)
def test_one_mount_for_the_whole_recording(mount):
    df = _turn(_join(_active(12)), mount)

    result = find_mount(df, _worn(df), **SETTINGS)

    assert result.eq(mount).all()
    assert result.index.equals(df.index)
    assert result.dtype == 'Int8'


@pytest.mark.parametrize('mount', [1, 2, 3])
def test_the_mount_changes_while_the_device_is_off(mount):
    df = _join(_active(20), _still(4), _turn(_active(20), mount))
    non_wear = _worn(df)
    non_wear.iloc[20 * WINDOW : 24 * WINDOW] = True

    result = find_mount(df, non_wear, **SETTINGS)

    assert result.iloc[: 20 * WINDOW].eq(0).all()
    assert result.iloc[20 * WINDOW : 24 * WINDOW].isna().all()
    assert result.iloc[24 * WINDOW :].eq(mount).all()


def test_one_strange_window_is_not_a_flip():
    df = _join(_active(20), _turn(_active(1), 3), _active(20))

    assert find_mount(df, _worn(df), **SETTINGS).eq(0).all()


def test_lying_still_takes_the_mount_of_the_windows_around_it():
    df = _turn(_join(_active(12), _still(30), _active(12)), 1)

    assert find_mount(df, _worn(df), **SETTINGS).eq(1).all()


def test_no_evidence_is_undecided():
    df = _join(_still(12))

    assert find_mount(df, _worn(df), **SETTINGS).eq(-1).all()


def test_non_wear_gives_no_evidence():
    df = _join(_still(12), _active(12))
    non_wear = _worn(df)
    non_wear.iloc[12 * WINDOW :] = True

    result = find_mount(df, non_wear, **SETTINGS)

    assert result.iloc[: 12 * WINDOW].eq(-1).all()
    assert result.iloc[12 * WINDOW :].isna().all()


def test_the_unit_and_the_time_zone_of_the_index_do_not_matter():
    df = _join(_active(20), _still(4), _turn(_active(20), 3))
    expected = find_mount(df, _worn(df), **SETTINGS)

    df.index = df.index.as_unit('ms').tz_localize('UTC').tz_convert('Europe/Copenhagen')

    assert find_mount(df, _worn(df), **SETTINGS).tolist() == expected.tolist()


def test_the_input_does_not_change():
    df = _join(_active(4))
    non_wear = _worn(df)
    before = df.copy(), non_wear.copy()

    find_mount(df, non_wear, **SETTINGS)

    pd.testing.assert_frame_equal(df, before[0])
    pd.testing.assert_series_equal(non_wear, before[1])


@pytest.mark.parametrize('window', [300, 600, 3600])
def test_other_windows(window):
    df = _join(_active(20), _still(4), _turn(_active(20), 3))
    non_wear = _worn(df)
    non_wear.iloc[20 * WINDOW : 24 * WINDOW] = True

    result = find_mount(df, non_wear, **SETTINGS | {'window': window})

    assert result.iloc[: 20 * WINDOW].eq(0).all()
    assert result.iloc[24 * WINDOW :].eq(3).all()


def test_a_window_below_5_minutes_is_refused():
    df = _join(_active(4))

    with pytest.raises(ValueError, match='300 seconds or more, not 299'):
        find_mount(df, _worn(df), **SETTINGS | {'window': 299})


def test_a_flip_needs_less_evidence_after_non_wear():
    df = _join(_active(20), _still(2), _turn(_active(4), 1))
    non_wear = _worn(df)
    non_wear.iloc[20 * WINDOW : 22 * WINDOW] = True

    after_non_wear = find_mount(df, non_wear, **SETTINGS)
    same_chance = find_mount(
        df, non_wear, **SETTINGS | {'change_chance_after_non_wear': SETTINGS['change_chance'] / 1000}
    )

    assert after_non_wear.iloc[-1] == 1
    assert same_chance.iloc[-1] != 1


def test_legacy_has_the_same_settings():
    assert LEGACY_CONFIG['thigh']['orientation'] == SETTINGS
