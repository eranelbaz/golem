import pytest
from exllamav3.generator import job

pytestmark = pytest.mark.nogpu


def test_huge_stop_strings_are_not_cached():
    job._cached_utf32.cache_clear()
    huge = ("x" * 5000, "stop")
    buffer, offsets = job._strings_to_utf32(huge)
    assert job._cached_utf32.cache_info().currsize == 0
    expected, ends = job._cached_utf32.__wrapped__(huge)
    assert (buffer == expected).all() and (offsets == ends).all()
    job._strings_to_utf32(("stop",))
    assert job._cached_utf32.cache_info()[2:] == (100, 1)
