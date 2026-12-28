import pytest
from exllamav3.generator import job

pytestmark = pytest.mark.nogpu


def test_huge_stop_strings_are_not_cached():
    job._cached_utf32.cache_clear()
    job._strings_to_utf32(("x" * 100_000,))
    assert job._cached_utf32.cache_info().currsize == 0
    job._strings_to_utf32(("stop",))
    assert job._cached_utf32.cache_info().currsize == 1
