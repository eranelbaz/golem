import traceback
import weakref
from types import SimpleNamespace

import pytest
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.generator import Generator
from exllamav3.generator.pagetable import PageTable

pytestmark = pytest.mark.nogpu


def test_a_failed_jobs_pages_are_not_reverted():
    pages = [SimpleNamespace(can_revert = True) for _ in range(4)]
    seen = []
    job = SimpleNamespace(sequences = [SimpleNamespace(allocated_pages = pages[:2]), SimpleNamespace(allocated_pages = pages[2:])],
                          serial_number = 1, deallocate_pages = lambda: seen.extend(page.can_revert for page in pages))
    Generator.reap_failed_job(SimpleNamespace(active_jobs = [job]), job, RuntimeError("x"), [])
    assert seen == [False] * 4


@pytest.mark.parametrize("fails", ["store", "fetch"])
def test_a_failed_allocation_claims_no_pages(fails):
    class Tier:
        disk_tier = None
        calls = 0

        def __contains__(self, _):
            return fails == "fetch"

        def store(self, *_):
            self.fail("store")

        def fetch(self, *_):
            self.fail("fetch")

        def fail(self, name):
            self.calls += name == fails
            if self.calls == 3:
                raise RuntimeError("no room")

    table = PageTable(SimpleNamespace(recurrent_cache = None), SimpleNamespace(max_num_tokens = 8 * PAGE_SIZE))
    table.allocate_pages([bytes([9, i]) * 8 for i in range(8)], 0, None)
    for page in table.all_pages:
        page.kv_position = PAGE_SIZE
    table.deallocate_pages(table.all_pages)
    table.cpu_tier = Tier()
    with pytest.raises(RuntimeError, match = "no room"):
        table.allocate_pages([bytes([7, i]) * 8 for i in range(4)], 1, None)
    assert table.num_unreferenced_pages() == 8 and not table.referenced_pages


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
