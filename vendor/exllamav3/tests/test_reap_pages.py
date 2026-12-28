import traceback
import weakref
from types import SimpleNamespace

import pytest
from exllamav3.generator.generator import Generator

pytestmark = pytest.mark.nogpu


def test_a_failed_jobs_pages_are_not_reverted():
    page = SimpleNamespace(can_revert = True)
    seen = []
    job = SimpleNamespace(sequences = [SimpleNamespace(allocated_pages = [page])], serial_number = 1,
                          deallocate_pages = lambda: seen.append(page.can_revert))
    Generator.reap_failed_job(SimpleNamespace(active_jobs = [job]), job, RuntimeError("x"), [])
    assert seen == [False]


def test_a_failed_jobs_tensors_are_freed_at_once():
    class Tensor:
        pass

    def step():
        tensor = Tensor()
        alive.append(weakref.ref(tensor))
        raise RuntimeError("no room")

    alive, results = [], []
    job = SimpleNamespace(sequences = [], serial_number = 1, deallocate_pages = lambda: None)
    try:
        step()
    except RuntimeError as e:
        Generator.reap_failed_job(SimpleNamespace(active_jobs = [job]), job, e, results)
    assert alive[0]() is None
    assert "in step" in "".join(traceback.format_exception(results[0]["error"]))
