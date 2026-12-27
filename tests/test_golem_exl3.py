import inspect
import json
import os
import socket
import sys
import threading
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
import golem_exl3
from golem_exl3 import (GIB, Broken, Lines, Overflow, Weights, cache_options, default_reserve, expert_room,
                        experts_per_layer, finish, lark, serve, split_ram, split_snapshots)

CARD = 25753026560                  # RX 7900 XTX
FREE = 86 * GIB
GLM = Weights(other = int(5.49 * GIB), state = int(0.21 * GIB), recurrent = int(0.14 * GIB),
              experts = int(89.01 * GIB), layers = 42, count = 288)
QWEN4 = Weights(other = int(1.91 * GIB), state = int(0.15 * GIB), recurrent = int(0.05 * GIB),
                experts = int(15.15 * GIB), layers = 40, count = 256)


def per_layer(weights, reserve, wanted = 0, frac = 1.0, total = CARD, ctx = 4096, chunk = 2048):
    room = expert_room(total, int(0.65 * GIB), int(reserve * GIB), 0, weights, ctx, chunk)
    return experts_per_layer(room, weights, wanted, frac)[0]


def test_the_reserve_and_the_model_decide_how_many_experts_fit():
    assert default_reserve(CARD) == 3 * GIB // 2
    assert default_reserve(100 * GIB) == 100 * GIB // 100 * 6
    assert (per_layer(GLM, 1.5), per_layer(GLM, 4)) == (39, 31)
    assert per_layer(QWEN4, 1.5) == 256                 # every expert fits: no streaming
    assert per_layer(QWEN4, 4) == 223
    assert (per_layer(GLM, 1.5, total = 20 * GIB), per_layer(GLM, 1.5, total = 32 * GIB)) == (26, 65)
    with pytest.raises(ValueError, match = "at most 13 experts per layer fit"):
        per_layer(GLM, 1.5, total = 16 * GIB)
    room = [expert_room(CARD, 0, 4 * GIB, 0, GLM, ctx, 2048) for ctx in (0, 131072)]
    assert room[0] - room[1] == GIB                     # the work buffers grow with ctx, next to the state
    assert per_layer(GLM, 1.5, chunk = 4096) < 39


def test_explicit_experts_are_clamped_to_what_fits_and_to_the_minimum():
    assert per_layer(GLM, 1.5, wanted = 20) == 20
    assert per_layer(GLM, 1.5, wanted = 100) == 39
    assert per_layer(GLM, 1.5, wanted = 8) == 14        # two layers of experts: 576 / 42
    assert per_layer(GLM, 1.5, frac = 0.5) == 19
    for reserve, frac in ((13.5, 1.0), (1.5, 0.1)):
        with pytest.raises(ValueError, match = "this model needs 14"):
            per_layer(GLM, reserve, frac = frac)


def ram(available = FREE, lockable = sys.maxsize, experts = GLM.experts, wanted = 0, snapshots = None,
        state = GLM.state, overcommit = False):
    pool, saved, notes = split_ram(available, lockable, experts, wanted, snapshots, state, overcommit)
    return pool / GIB, saved / GIB, len(notes)


def test_ram_follows_the_rules_for_gguf():
    assert ram(wanted = 40) == (40, 2, 0)
    assert ram() == (64, 2, 0)                          # three quarters of free RAM, whole GiB
    assert ram(experts = QWEN4.experts, wanted = 24)[0] == QWEN4.experts / GIB
    assert ram(experts = 0) == (0, 2, 0)
    # Saved state gives way first when its size is the default, then the pool
    assert ram(wanted = 77, state = GIB) == (77, 1, 0)
    assert ram(wanted = 80, state = GIB) == (77, 1, 1)
    assert ram(wanted = 77, snapshots = 4 * GIB) == (74, 4, 1)
    assert ram(wanted = 200, overcommit = True)[0] == GLM.experts / GIB
    # The lock limit
    assert ram(lockable = 10 * GIB) == (8, 2, 0)
    with pytest.raises(ValueError, match = "locked memory"):
        ram(lockable = 10 * GIB, wanted = 40)
    with pytest.raises(ValueError, match = "locked memory"):
        ram(lockable = 0)
    with pytest.raises(ValueError, match = "below one full conversation"):
        ram(snapshots = GIB, state = 2 * GIB)
    with pytest.raises(ValueError, match = "free RAM"):
        ram(available = 9 * GIB, wanted = 40)


def test_the_whole_pool_has_a_slot_for_every_expert():
    for weights in (GLM, QWEN4):
        experts = weights.layers * weights.count
        slot = (weights.experts // experts + 8191) // 4096 * 4096       # `ram_stride` in expert_stream.py
        assert golem_exl3.whole_pool(weights) // slot - 32 == experts > weights.experts // slot - 32


def test_a_closed_output_does_not_fail_a_request():
    class Closed:
        def write(self, _):
            raise BrokenPipeError
    golem_exl3.log("text", Closed())


def test_control_tokens_are_silent_except_golems_tags():
    contents = [("a", False), ("<|user|>", True), ("<|begin_of_box|>", False), ("<think>", True), ("</tool_call>", False)]
    added = {i: SimpleNamespace(content = c, special = s) for i, (c, s) in enumerate(contents)}
    pieces = [c for c, _ in contents]
    tokenizer = SimpleNamespace(
        extended_id_to_piece = dict(enumerate(pieces)), get_id_to_piece_list = lambda _: pieces,
        tokenizer = SimpleNamespace(get_added_tokens_decoder = lambda: added))
    golem_exl3.hide_control_tokens(tokenizer)
    assert pieces == ["a", "", "", "<think>", "</tool_call>"] == list(tokenizer.extended_id_to_piece.values())


def test_saved_state_holds_pages_and_checkpoints():
    pages, checkpoints = split_snapshots(4 * GIB, GLM)
    assert pages + checkpoints == 4 * GIB and pages >= 2 * GIB and checkpoints >= 8 * GLM.recurrent
    assert split_snapshots(0, GLM) == (0, 0)
    assert split_snapshots(GIB, Weights(0, GIB, 0, 0, 0, 0)) == (GIB, 0)
    # GLM at ctx 131072: the least that is accepted still holds one full conversation
    long = Weights(0, state = 229, recurrent = 14, experts = 0, layers = 0, count = 0)
    assert split_snapshots(229, long) == (215, 14)


SCANNERS = r"""root ::= "a" (until-1 "</")? until-2 " " userId
until-1 ::= | [<] until-1-01 | [^<] until-1
until-1-01 ::= | [<] until-1-01 | [^/<] until-1
until-1-02 ::= | [x] until-1
until-2 ::= | [<] until-2-01 | [^<] until-2
until-2-01 ::= | [^<c] until-2
userId ::= "\"" [a-c\-]{2} ac-3
ac-3 ::= [\n] | [^\n] ac-3
"""


def test_text_scanners_are_turned_around_without_unreachable_states():
    assert lark(SCANNERS).splitlines() == [
        "%llguidance {}",
        'start: r5 " " r1',
        r'r1: "\"" /[\x{61}-\x{63}\x{2d}]/{2,2} r8',
        "r2: r3 | r4",
        r'r3: "" | r3 /[^\x{3c}]/ | r4 /[^\x{2f}\x{3c}]/',
        r"r4: r3 /[\x{3c}]/ | r4 /[\x{3c}]/",
        "r5: r6 | r7",
        'g6: r2 "<" "/"',
        r'r6: "a" g6? | r6 /[^\x{3c}]/ | r7 /[^\x{3c}\x{63}]/',
        r"r7: r6 /[\x{3c}]/",
        r"r8: r9 /[\x{a}]/",
        r'r9: "" | r9 /[^\x{a}]/']


def test_grammars_become_single_characters():
    assert lark('root ::= start | [^a-c-]*\nstart ::= "ab" .+ ("é" |)').splitlines()[1:] == [
        r"start: r1 | /[^\x{61}-\x{63}\x{2d}]/*",
        r'g1: "\u00e9" | ""',
        'r1: "a" "b" /(?s:.)/+ g1']
    # A repetition is of the whole literal, and of what is repeated already.
    assert lark('root ::= "ab"{2} [a]+? "c"?').splitlines()[1:] == [
        'g0: "a" "b"', r"g2: /[\x{61}]/+", 'g4: "c"', "start: g0{2,2} g2? g4?"]
    with pytest.raises(golem_exl3.Refused, match = "unexpected"):
        lark("root ::= <[12]>")


def test_cache_types_are_named_as_in_gguf():
    assert cache_options("f16/f16", True) == {}
    assert cache_options("q8_0/q4_0", False) == {"k_bits": 8, "v_bits": 4}
    for bad in (("f16/q8_0", False), ("bf16/bf16", False), ("q8_0/q4_0", True)):
        with pytest.raises(ValueError, match = "cache_type"):
            cache_options(*bad)


def test_the_end_of_an_answer():
    assert finish({"eos_reason": "stop_token", "new_tokens": 3}, []) == ("stop", 2, None)       # not the end token
    assert finish({"eos_reason": "end_filter", "new_tokens": 3}, []) == ("stop", 3, None)
    assert finish({"eos_reason": "max_new_tokens", "new_tokens": 3}, []) == ("length", 3, None)
    hit = {"eos_reason": "stop_string", "eos_triggering_string": "ab", "new_tokens": 3, "held": {"text": "abc"}}
    assert finish(hit, ["x", "ab"]) == ("stop", 3, 1)
    assert finish(hit, ["a", "ab"]) == ("stop", 3, 0)                                           # the first that matches
    assert finish(hit, ["", "ab"]) == ("stop", 3, 1)


def test_lines_joins_split_messages_and_reports_the_end():
    a, b = socket.socketpair()
    lines = Lines(b)
    assert lines.poll() is False
    a.sendall(b'{"op": "lo')
    assert lines.poll() is False
    a.sendall(b'ad"}\n{"op": "cancel"}\n')
    assert lines.next() == {"op": "load"}
    assert lines.poll() is True
    assert lines.next() == {"op": "cancel"}
    a.close()
    assert lines.poll() is True
    assert lines.next() is None


class OutOfMemoryError(RuntimeError):
    pass


class ExpertReadError(OSError):
    pass


def test_load_takes_what_golem_sends():
    """The other end's list is in `every_setting_reaches_the_engine` in worker/exl3.rs"""
    assert set(inspect.signature(golem_exl3.Engine.load).parameters) == {
        "self", "model", "path", "ctx", "ram_experts_gib", "device_cache_experts", "vram_experts_frac", "vram_reserve",
        "cache_types", "prefill_ubatch", "snapshot_ram", "coresident", "overcommit"}


def test_only_failures_that_would_repeat_are_fatal():
    def step(outcome):
        def work():
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        return golem_exl3.Engine.step(work)

    assert step([{"stage": "streaming"}]) == [{"stage": "streaming"}]
    assert step(None) == []                             # a cancel returns nothing
    with pytest.raises(Broken, match = "RuntimeError: HIP error"):
        step(RuntimeError("HIP error"))
    with pytest.raises(Broken):
        step([{"stage": "error", "error": RuntimeError("HIP error")}])
    for passing in (OutOfMemoryError("no room"), RuntimeError("CUDA out of memory. Tried"), golem_exl3.Refused("grammar")):
        with pytest.raises(type(passing)):
            step(passing)
    for lost in (ExpertReadError("expert 7: Input/output error"), RuntimeError("ngram_gather_cpu: short read")):
        with pytest.raises(golem_exl3.Lost, match = str(lost)):
            step(lost)
    with pytest.raises(OSError, match = "No space left"):       # Triton's kernel cache, not the model's disk
        step(OSError("No space left on device"))


def test_each_failure_has_its_kind():
    kinds = {Broken("x"): "fatal", golem_exl3.Lost("x"): "storage", OutOfMemoryError("x"): "memory",
             RuntimeError("HIP out of memory"): "memory", golem_exl3.Refused("x"): "invalid", OSError("no such file"): "request"}
    assert [golem_exl3.failure(e)["kind"] for e in kinds] == list(kinds.values())
    assert golem_exl3.failure(ValueError("x"))["message"] == "ValueError: x"


class FakeEngine:
    def __init__(self):
        self.calls, self.dead = [], False

    def load(self, model, **settings):
        self.calls.append(("load", model, settings))
        if model == "bad":
            raise AssertionError("expert stream: gateless experts are not supported")
        return {"notes": ["a note"], "locked": 4096}

    def unload(self, model):
        self.calls.append(("unload", model))

    def recover(self):
        assert sys.exc_info() == (None, None, None)
        self.calls.append(("recover",))
        if self.dead:
            raise RuntimeError("HIP error")

    def close(self):
        self.calls.append(("close",))

    def generate(self, request, emit, cancelled):
        prompt = request["prompt"]
        if prompt == "long":
            raise Overflow(5000, 4096)
        emit(event = "text", text = "hé")
        while prompt == "wait" and not cancelled():
            emit(event = "progress")
        if prompt == "broken":
            raise Broken("RuntimeError: HIP error")
        return dict(event = "done", finish = "stop", prompt_tokens = 1, completion_tokens = 1, stop_index = None)


@pytest.fixture
def link():
    a, b = socket.socketpair()
    a.settimeout(10)
    engine = FakeEngine()
    thread = threading.Thread(target = serve, args = (b, engine))
    thread.start()
    replies = a.makefile("r", encoding = "utf-8")
    assert json.loads(replies.readline()) == {"event": "ready"}

    def ask(**message):
        a.sendall((json.dumps(message) + "\n").encode())

    yield ask, lambda: json.loads(replies.readline()), engine
    replies.close()
    a.close()
    thread.join(10)
    assert not thread.is_alive()
    assert engine.calls[-1] == ("close",)


def test_requests_get_their_replies(link):
    ask, reply, engine = link
    ask(op = "load", model = "m", ctx = 4096)
    assert reply() == {"event": "loaded", "notes": ["a note"], "locked": 4096}
    ask(op = "generate", model = "m", prompt = "hi")
    assert reply() == {"event": "text", "text": "hé"}
    assert reply()["event"] == "done"
    ask(op = "unload", model = "m")
    assert reply() == {"event": "unloaded"}
    assert engine.calls == [("load", "m", {"ctx": 4096}), ("unload", "m")]


def test_failures_get_one_reply_after_the_cleanup_and_the_loop_goes_on(link):
    ask, reply, engine = link
    ask(op = "load", model = "bad", ctx = 4096)
    assert reply() == {"event": "error", "kind": "request",
                       "message": "AssertionError: expert stream: gateless experts are not supported"}
    assert engine.calls[-1] == ("recover",)
    ask(op = "generate", prompt = "long")
    assert reply() == {"event": "overflow", "prompt_tokens": 5000, "ctx": 4096}
    ask(op = "generate", prompt = "broken")
    assert reply()["event"] == "text"
    assert reply() == {"event": "error", "kind": "fatal", "message": "RuntimeError: HIP error"}
    assert engine.calls.count(("recover",)) == 1        # a broken card may not answer: no cleanup first
    engine.dead = True
    ask(op = "load", model = "bad", ctx = 4096)
    failed = reply()
    assert failed["kind"] == "fatal" and failed["message"].endswith("then the card failed: RuntimeError: HIP error")
    ask(op = "generate", prompt = "hi")
    assert [reply()["event"], reply()["event"]] == ["text", "done"]


def test_the_end_is_seen_before_a_cleanup_that_never_returns():
    a, b = socket.socketpair()
    a.settimeout(10)
    engine, answered = FakeEngine(), threading.Event()
    engine.close = answered.wait
    thread = threading.Thread(target = serve, args = (b, engine), daemon = True)
    thread.start()
    a.shutdown(socket.SHUT_WR)
    with a.makefile("r") as replies:
        assert replies.read() == '{"event": "ready"}\n'
    assert thread.is_alive()
    answered.set()
    thread.join(10)
    a.close()
    b.close()


def test_cancel_reaches_a_running_request_and_a_late_one_is_ignored(link):
    ask, reply, _ = link
    ask(op = "generate", prompt = "wait")
    assert reply()["event"] == "text"
    ask(op = "cancel")
    while (r := reply())["event"] == "progress":
        pass
    assert r["event"] == "done"
    ask(op = "cancel")
    ask(op = "unload", model = "m")
    assert reply() == {"event": "unloaded"}
