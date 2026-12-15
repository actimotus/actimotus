"""`Activities(orientation=...)` takes None, 'basic' or 'full', and nothing else."""

import pytest

from actimotus import Activities


def test_no_correction_is_the_default():
    assert Activities().orientation is None


@pytest.mark.parametrize('orientation', ['basic', 'full', 'BASIC', 'Full'])
def test_the_corrections_are_not_implemented_yet(orientation):
    with pytest.raises(NotImplementedError, match=orientation.lower()):
        Activities(orientation=orientation)


@pytest.mark.parametrize('orientation', [True, False, 'default', '', 1])
def test_other_values_are_refused(orientation):
    with pytest.raises(ValueError, match="orientation must be None, 'basic' or 'full'"):
        Activities(orientation=orientation)
