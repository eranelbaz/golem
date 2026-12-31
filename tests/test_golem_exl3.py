import inspect
import json
import math
import os
import socket
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
import golem_exl3
from golem_exl3 import (GIB, Broken, Lines, Overflow, Weights, cache_options, expert_room, experts_per_layer,
                        finish, lark, serve, split_snapshots)

CARD = 25753026560                  # RX 7900 XTX
FREE = 86 * GIB
GLM = Weights(other = int(5.49 * GIB), state = int(0.21 * GIB), recurrent = int(0.14 * GIB),
              experts = int(89.01 * GIB), layers = 42, count = 288, largest = int(89.01 * GIB) // (42 * 288))
QWEN4 = Weights(other = int(1.91 * GIB), state = int(0.15 * GIB), recurrent = int(0.05 * GIB),
                experts = int(15.15 * GIB), layers = 40, count = 256, largest = int(15.15 * GIB) // (40 * 256))


def per_layer(weights, reserve, wanted = 0, frac = 1.0, total = CARD, ctx = 4096, chunk = 2048):
    room = expert_room(total, int(0.65 * GIB), int(reserve * GIB), 0, weights, ctx, chunk)
    return experts_per_layer(room, weights, wanted, frac)[0]


def test_the_reserve_and_the_model_decide_how_many_experts_fit():
    assert (per_layer(GLM, 1.5), per_layer(GLM, 4)) == (39, 31)
    assert per_layer(QWEN4, 1.5) == 256                 # every expert fits: no streaming
    assert per_layer(QWEN4, 4) == 223
    assert (per_layer(GLM, 1.5, total = 20 * GIB), per_layer(GLM, 1.5, total = 32 * GIB)) == (26, 65)
    with pytest.raises(ValueError, match = "at most 6 experts per layer fit"):
        per_layer(GLM, 1.5, total = 14 * GIB)
    room = [expert_room(CARD, 0, 4 * GIB, 0, GLM, ctx, 2048) for ctx in (0, 131072)]
    assert room[0] - room[1] == GIB                     # the work buffers grow with ctx, next to the state
    assert per_layer(GLM, 1.5, chunk = 4096) < 39


def test_explicit_experts_are_clamped_to_what_fits_and_to_the_minimum():
    assert per_layer(GLM, 1.5, wanted = 20) == 20
    assert per_layer(GLM, 1.5, wanted = 100) == 39
    assert per_layer(GLM, 1.5, wanted = 4) == 7         # one layer of experts: 288 / 42
    assert per_layer(GLM, 1.5, frac = 0.5) == 19
    for reserve, frac in ((13.5, 1.0), (1.5, 0.1)):
        with pytest.raises(ValueError, match = "this model needs 7"):
            per_layer(GLM, reserve, frac = frac)


def test_state_grows_with_parallel():
    two = GLM.times(2)
    assert (two.state, two.recurrent, two.other) == (2 * GLM.state, 2 * GLM.recurrent, GLM.other)
    assert expert_room(CARD, 0, GIB, 0, GLM, 4096, 2048) - expert_room(CARD, 0, GIB, 0, two, 4096, 2048) == GLM.state


def test_two_long_conversations_need_a_small_reserve():
    two = replace(GLM, state = int(2.29 * GIB)).times(2)
    assert [per_layer(two, reserve, ctx = 131072) for reserve in (1.5, 3)] == [21, 17]
    with pytest.raises(ValueError, match = "at most 4 experts per layer fit"):
        per_layer(two, 7, ctx = 131072)


def test_weigh_gives_the_size_of_one_conversation():
    layer = lambda size: SimpleNamespace(storage_size = lambda: size)
    cache = SimpleNamespace(layers = {0: layer(600)}, recurrent_layers = {0: layer(200)})

    class Model(list):
        modules = ()
    weights = golem_exl3.weigh(SimpleNamespace(stc = None), Model(), cache, 2)
    assert (weights.state, weights.recurrent) == (400, 100)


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
    assert split_snapshots(GIB, Weights(0, GIB, 0, 0, 0, 0, 0)) == (GIB, 0)
    # GLM at ctx 131072: the least that is accepted still holds one full conversation
    long = Weights(0, state = 229, recurrent = 14, experts = 0, layers = 0, count = 0, largest = 0)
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
        "self", "model", "path", "engram_dir", "ctx", "device_cache_experts", "vram_experts_frac", "vram_reserve",
        "cache_types", "prefill_ubatch", "parallel", "coresident", "others", "replicas", "ratios", "host", "fit"}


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
        self.running = {}

    def load(self, model, fit = None, **settings):
        self.calls.append(("load", model, settings))
        if model == "bad":
            raise AssertionError("expert stream: gateless experts are not supported")
        return {"notes": ["a note"], "locked": 4096}

    def plan(self, model, fit = None, **settings):
        return {"per_layer": 3}

    def unload(self, model):
        self.calls.append(("unload", model))

    def recover(self):
        assert sys.exc_info() == (None, None, None)
        self.calls.append(("recover",))
        if self.dead:
            raise RuntimeError("HIP error")

    def close(self):
        self.calls.append(("close",))

    def start(self, request):
        if request["prompt"] == "long":
            raise Overflow(5000, 4096)
        if request["prompt"] == "refused":
            raise golem_exl3.Refused("no")
        self.running[request["id"]] = request["prompt"]

    def advance(self, emit):
        """Like the real one, it never raises for a failed request: it emits the error"""
        for rid, prompt in list(self.running.items()):
            if prompt == "waiting":
                emit(event = "progress", id = rid)
                continue
            emit(event = "text", id = rid, text = "hé")
            if prompt == "wait":
                self.running[rid] = "waiting"
                continue
            del self.running[rid]
            if prompt == "broken":
                emit(**golem_exl3.failure(Broken("RuntimeError: HIP error")), id = rid)
            else:
                emit(event = "done", id = rid, finish = "stop", prompt_tokens = 1, completion_tokens = 1,
                     stop_index = None)

    def cancel(self, rid, emit):
        if self.running.pop(rid, None) is not None:
            emit(event = "done", id = rid, finish = "cancelled", prompt_tokens = 1, completion_tokens = 1,
                 stop_index = None)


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
    ask(op = "generate", id = 0, model = "m", prompt = "hi")
    assert reply() == {"event": "text", "id": 0, "text": "hé"}
    assert reply()["event"] == "done"
    ask(op = "unload", model = "m")
    assert reply() == {"event": "unloaded"}
    assert engine.calls == [("load", "m", {"ctx": 4096}), ("unload", "m")]


def test_a_plan_gets_its_reply(link):
    ask, reply, _ = link
    ask(op = "plan", model = "m")
    assert reply() == {"event": "planned", "per_layer": 3}


def test_a_load_asks_golem_to_fit_the_ram(link):
    ask, reply, engine = link
    engine.load = lambda model, fit, **_: {"fitted": fit(1, 2, 3, 4)}
    question = {"event": "fit", "available": 1, "lockable": 2, "experts": 3, "state": 4}
    ask(op = "load", model = "m")
    assert reply() == question
    ask(op = "fit", pool = 5, snapshots = 6, notes = ["n"])
    assert reply() == {"event": "loaded", "fitted": [5, 6, ["n"]]}
    ask(op = "load", model = "m")
    assert reply() == question
    ask(op = "fit", error = "no room")
    assert reply() == {"event": "error", "kind": "infeasible", "message": "no room"}


def test_a_golem_that_is_gone_during_a_fit_ends_the_loop():
    a, b = socket.socketpair()
    a.settimeout(10)
    engine = FakeEngine()
    engine.load = lambda fit, **_: fit(1, 2, 3, 4)
    thread = threading.Thread(target = serve, args = (b, engine), daemon = True)
    thread.start()
    with a.makefile("r") as replies:
        assert json.loads(replies.readline()) == {"event": "ready"}
        a.sendall(b'{"op": "load", "model": "m"}\n')
        assert json.loads(replies.readline())["event"] == "fit"
        a.shutdown(socket.SHUT_WR)
        assert replies.read() == ""
    thread.join(10)
    a.close()
    b.close()
    assert not thread.is_alive() and engine.calls == [("close",)]


def test_failures_get_one_reply_after_the_cleanup_and_the_loop_goes_on(link):
    ask, reply, engine = link
    ask(op = "load", model = "bad", ctx = 4096)
    assert reply() == {"event": "error", "kind": "request",
                       "message": "AssertionError: expert stream: gateless experts are not supported"}
    assert engine.calls[-1] == ("recover",)
    ask(op = "generate", id = 0, prompt = "long")
    assert reply() == {"event": "overflow", "id": 0, "prompt_tokens": 5000, "ctx": 4096}
    ask(op = "generate", id = 0, prompt = "broken")
    assert reply()["event"] == "text"
    assert reply() == {"event": "error", "id": 0, "kind": "fatal", "message": "RuntimeError: HIP error"}
    assert engine.calls.count(("recover",)) == 1        # a broken card may not answer: no cleanup first
    engine.dead = True
    ask(op = "load", model = "bad", ctx = 4096)
    failed = reply()
    assert failed["kind"] == "fatal" and failed["message"].endswith("then the card failed: RuntimeError: HIP error")
    ask(op = "generate", id = 0, prompt = "hi")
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
    ask(op = "generate", id = 0, prompt = "wait")
    assert reply()["event"] == "text"
    ask(op = "cancel", id = 0)
    while (r := reply())["event"] == "progress":
        pass
    assert r["event"] == "done"
    ask(op = "cancel", id = 0)
    ask(op = "unload", model = "m")
    assert reply() == {"event": "unloaded"}


def test_two_requests_run_together_and_one_cancel_ends_one(link):
    ask, reply, _ = link
    ask(op = "generate", id = 0, prompt = "wait")
    ask(op = "generate", id = 1, prompt = "hi")
    seen = []
    while not any(r["event"] == "done" for r in seen):
        seen.append(reply())
    assert seen[-1]["id"] == 1
    ask(op = "cancel", id = 0)
    while (r := reply())["event"] != "done":
        assert r["id"] == 0
    assert (r["id"], r["finish"]) == (0, "cancelled")


def test_the_cleanup_does_not_wait_for_the_other_request(link):
    ask, reply, engine = link
    ask(op = "generate", id = 0, prompt = "wait")
    ask(op = "generate", id = 1, prompt = "refused")
    while (r := reply())["event"] != "error":
        assert r["id"] == 0
    assert (r["id"], r["kind"]) == (1, "invalid") and engine.calls == [("recover",)]
    ask(op = "cancel", id = 0)
    while reply()["event"] != "done":
        pass
    ask(op = "unload", model = "m")
    assert reply() == {"event": "unloaded"}
    assert engine.calls == [("recover",), ("unload", "m")]


def test_shortages_of_one_step_are_one_failure_to_golem(link):
    ask, reply, engine = link

    def advance(emit):
        for rid in list(engine.running):
            del engine.running[rid]
            emit(**golem_exl3.failure(OutOfMemoryError("no room")), id = rid)
    engine.advance = advance
    engine.running.update({1: "a", 2: "b"})
    ask(op = "generate", id = 3, prompt = "c")
    assert [reply()["kind"] for _ in range(3)] == ["request", "request", "memory"]


class Generator:
    def __init__(self, *steps, fails = ()):
        self.steps, self.fails, self.log = list(steps), fails, []
        self.active_jobs, self.pending_jobs = [], []
        self.serial = 0
        self.pagetable = SimpleNamespace(access_serial = 7, last_defrag_serial = 7,
                                         reset_page_table = lambda: self.log.append("reset"))

    def iterate(self):
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    def enqueue(self, job):
        if "enqueue" in self.fails:
            raise AssertionError("Job requires 9 pages")
        self.serial += 1
        return self.serial - 1

    def cancel(self, job):
        self.log.append(("cancel", job.name))
        if "cancel" in self.fails and job.name == "a":
            raise OutOfMemoryError("no room")

    def reap_failed_job(self, job, error, results):
        self.log.append(("reap", job.name))

    def clear_queue(self):
        self.log.append("clear")


def job(name):
    return SimpleNamespace(name = name, new_tokens = 2)


def running_engine(generator, grammar = None):
    """Requests 0 (`a`) and 1 (`b`) are running; `grammar` is that of 0"""
    engine = golem_exl3.Engine()
    engine.generator = generator
    engine.running = {0: golem_exl3.Running(job("a"), [], 5, [], grammar),
                      1: golem_exl3.Running(job("b"), [], 5, [], None)}
    generator.active_jobs = [running.job for running in engine.running.values()]
    return engine


def advance(engine):
    out = []
    engine.advance(lambda **event: out.append(event))
    return [(r["event"], r["id"], r.get("kind")) for r in out]


def text(rid):
    return dict(job = SimpleNamespace(identifier = rid), stage = "streaming", text = "x", eos = False)


def error(rid, e):
    return dict(job = SimpleNamespace(identifier = rid), serial = rid, stage = "error", eos = True, error = e)


def test_several_requests_can_be_enqueued():
    generator, engine = Generator(), golem_exl3.Engine()
    for rid in range(3):
        engine.enqueue(generator, rid, golem_exl3.Running(job("x"), [], 5, [], None))
    assert list(engine.running) == [0, 1, 2]


def test_one_jobs_error_leaves_the_other_running():
    engine = running_engine(Generator([error(0, OutOfMemoryError("x")), text(1)], [text(1)]))
    assert advance(engine) == [("error", 0, "memory"), ("text", 1, None)]
    assert advance(engine) == [("text", 1, None)]
    assert list(engine.running) == [1]


def test_a_failed_grammar_cancels_only_its_request():
    generator = Generator([text(0), text(1)])
    engine = running_engine(generator, grammar = SimpleNamespace(failed = "tool-call grammar: no"))
    assert advance(engine)[-1] == ("error", 0, "invalid")
    assert list(engine.running) == [1] and generator.log == [("cancel", "a")]


def test_a_failed_grammar_whose_cancel_fails_too_ends_only_its_request():
    generator = Generator([text(0), text(1)], fails = ("cancel",))
    engine = running_engine(generator, grammar = SimpleNamespace(failed = "tool-call grammar: no"))
    assert advance(engine)[-1] == ("error", 0, "invalid")
    assert list(engine.running) == [1] and generator.log == [("cancel", "a"), ("reap", "a")]


def test_a_failed_grammar_is_no_answer_even_when_the_job_ended():
    ended = dict(text(0), eos = True, eos_reason = "end_filter", new_tokens = 3)
    engine = running_engine(Generator([ended, text(1)]), grammar = SimpleNamespace(failed = "tool-call grammar: no"))
    assert advance(engine) == [("text", 1, None), ("error", 0, "invalid")]


@pytest.mark.parametrize("error, kinds, cleaned", [
    (OutOfMemoryError("x"), ["memory", "memory"], True),
    (OSError("disk full"), ["request", "request"], True),
    (ExpertReadError("expert 7"), ["storage", "storage"], True),
    (RuntimeError("HIP error"), ["fatal", "fatal"], False)])
def test_an_iterate_that_raises_ends_every_request(error, kinds, cleaned):
    generator = Generator(error)
    engine = running_engine(generator)
    assert advance(engine) == [("error", 0, kinds[0]), ("error", 1, kinds[1])]
    assert engine.running == {} and generator.log == (["clear", "reset"] if cleaned else [])


def test_the_stack_of_a_failure_is_logged(capfd):
    advance(running_engine(Generator(RuntimeError("HIP error"))))
    logged = capfd.readouterr().err
    assert "request 0, 1 failed" in logged and "Traceback" in logged and "in iterate" in logged
    advance(running_engine(Generator([error(1, OutOfMemoryError("no room"))])))
    logged = capfd.readouterr().err
    assert "request 1 failed" in logged and "OutOfMemoryError: no room" in logged


def test_a_fatal_job_error_ends_every_request():
    generator = Generator([error(0, RuntimeError("HIP error"))])
    assert [kind for _, _, kind in advance(running_engine(generator))] == ["fatal", "fatal"]


def test_a_failed_start_leaves_the_running_requests():
    generator = Generator(fails = ("enqueue",))
    engine = running_engine(generator)
    with pytest.raises(AssertionError):             # not `Broken`: only this request fails
        engine.enqueue(generator, 2, golem_exl3.Running(job("c"), [], 5, [], None))
    assert list(engine.running) == [0, 1] and generator.log == [("cancel", "c")]


def test_a_failed_cancel_leaves_the_other_request():
    generator, out = Generator(fails = ("cancel",)), []
    engine = running_engine(generator)
    engine.cancel(0, lambda **event: out.append(event))
    assert [(r["id"], r["kind"]) for r in out] == [(0, "memory")]
    assert list(engine.running) == [1] and generator.log == [("cancel", "a"), ("reap", "a")]


def test_a_failed_cancel_of_the_last_request_resets_the_pages():
    generator, out = Generator(fails = ("cancel",)), []
    engine = running_engine(generator)
    del engine.running[1]
    generator.active_jobs.pop()
    engine.cancel(0, lambda **event: out.append(event))
    assert [(r["id"], r["kind"]) for r in out] == [(0, "memory")]
    assert engine.running == {} and generator.log == [("cancel", "a"), "clear", "reset"]


def test_a_failed_cancel_after_the_other_job_ended_resets_the_pages():
    ended = dict(text(1), eos = True, eos_reason = "end_filter", new_tokens = 3)
    generator = Generator([text(0), ended], fails = ("cancel",))
    engine = running_engine(generator, grammar = SimpleNamespace(failed = "no"))
    engine.running[1].grammar = SimpleNamespace(failed = "no")
    generator.active_jobs.pop()                     # the fork drops a job that ended
    assert [rid for _, rid, _ in advance(engine)] == [0, 1]
    assert engine.running == {} and generator.log == [("cancel", "a"), "clear", "reset"]


def test_replies_carry_the_requests_own_figures():
    ended = dict(text(1), text = "b", eos = True, eos_reason = "stop_string", eos_triggering_string = "B", new_tokens = 9)
    engine, out = running_engine(Generator([dict(text(0), text = "a"), ended], [])), []
    window = SimpleNamespace(sustain_range = None)
    engine.running[0].penalties = [window]
    engine.running[1].stop, engine.running[1].prompt_tokens = ["A", "B"], 7
    engine.advance(lambda **event: out.append(event))
    assert out == [dict(event = "text", id = 0, text = "a"), dict(event = "text", id = 1, text = "b"),
                   dict(event = "done", id = 1, finish = "stop", prompt_tokens = 7, completion_tokens = 9, stop_index = 1)]
    assert window.sustain_range == 2
    out.clear()
    engine.advance(lambda **event: out.append(event))       # golem admits and cancels only between replies
    assert out == [dict(event = "progress", id = 0)]
    out.clear()
    engine.cancel(0, lambda **event: out.append(event))
    assert out == [dict(event = "done", id = 0, finish = "cancelled", prompt_tokens = 5, completion_tokens = 2,
                        stop_index = None)]


def test_a_failing_grammar_is_recorded_not_raised(monkeypatch):
    class Matcher:
        broken = False

        def __init__(self, *_, **__):
            pass

        def is_error(self):
            return self.broken

        def get_error(self):
            return "too complex\nmore"

        def is_stopped(self):
            return self.broken

        def reset(self):
            pass

        def consume_tokens(self, _):
            pass

        def consume_token(self, _):
            self.broken = True

    filled = []
    mask = SimpleNamespace(ctypes = SimpleNamespace(data = 0), nbytes = 4, fill = filled.append)
    monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace(empty = lambda *_, **__: mask, int32 = None))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        from_numpy = lambda _: SimpleNamespace(unsqueeze = lambda _: "mask")))
    monkeypatch.setitem(sys.modules, "exllamav3.generator.filter", SimpleNamespace(
        Filter = type("Filter", (), {"__init__": lambda self, *_: None})))
    monkeypatch.setitem(sys.modules, "llguidance", SimpleNamespace(LLMatcher = Matcher, LLParserLimits = lambda **_: None))
    tokenizer = SimpleNamespace(encode = lambda *_, **__: [SimpleNamespace(tolist = lambda: [5])],
                                tokenizer = SimpleNamespace(get_added_tokens_decoder = dict))
    tools = golem_exl3.tool_filter(tokenizer, SimpleNamespace(vocab_size = 32), 'root ::= "a"', "<tool_call>", "")
    assert tools.failed is None
    tools.accept_token(1)                                                   # inside `iterate`, so it must not raise
    assert tools.failed == "tool-call grammar: too complex"
    assert not tools.is_completed() and tools.get_next_logit_mask() == "mask" and filled == [-1]


def test_the_stack_of_a_failed_cleanup_is_logged(capfd):
    def clear_queue():
        raise OutOfMemoryError("no room to clean up")

    generator = Generator(OSError("disk full"))
    generator.clear_queue = clear_queue
    advance(running_engine(generator))
    assert "in clear_queue" in capfd.readouterr().err


def test_a_card_error_in_a_load_is_answered_before_anything_is_freed():
    engine, freed = golem_exl3.Engine(), []
    net = SimpleNamespace(unload = lambda: freed.append(1))
    config = SimpleNamespace(stc = SimpleNamespace(close = lambda: None))
    with pytest.raises(Broken):
        engine.load_failed(net, config, RuntimeError("HIP error"))
    assert freed == []
    with pytest.raises(AssertionError):
        engine.load_failed(net, config, AssertionError("gateless"))


def test_a_fatal_load_is_answered_with_nothing_freed():
    a, b = socket.socketpair()
    a.settimeout(10)
    engine, freed, closing = golem_exl3.Engine(), [], threading.Event()
    net = SimpleNamespace(unload = lambda: freed.append(1))
    engine.load = lambda **_: engine.load_failed(net, None, RuntimeError("HIP error"))
    engine.close = closing.wait
    thread = threading.Thread(target = serve, args = (b, engine), daemon = True)
    thread.start()
    a.sendall(b'{"op": "load", "model": "m"}\n')
    a.shutdown(socket.SHUT_WR)
    with a.makefile("r") as replies:
        assert [json.loads(line).get("kind") for line in replies] == [None, "fatal"]
    assert freed == []
    closing.set()
    thread.join(10)
    a.close()
    b.close()


@pytest.fixture
def fake_fork(monkeypatch):
    """Enough of PyTorch and the fork for `Engine.load`; `made` holds what it built"""
    made = {}

    class Net:
        def load(self, **_):
            if "error" in made:
                raise made["error"]

        def unload(self):
            made["unloaded"] = True

    config = SimpleNamespace(infer_params = SimpleNamespace(), eos_token_id_list = [], stc = SimpleNamespace(
        directory = "", close = lambda: made.update(closed = True)))

    def cache(net, **options):
        made["cache"] = options

    def generator(**options):
        made["generator"] = options
        return SimpleNamespace(cpu_page_cache = SimpleNamespace(arena = SimpleNamespace(pinned = False)))

    place = SimpleNamespace(pci_domain_id = 0, pci_bus_id = 0, pci_device_id = 0)
    cuda = SimpleNamespace(get_device_properties = lambda _: place, memory_allocated = lambda: 0, empty_cache = lambda: None,
                           is_initialized = lambda: False, set_per_process_memory_fraction = lambda _: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda = cuda))
    monkeypatch.setitem(sys.modules, "exllamav3.cache", SimpleNamespace(CacheLayer_quant = None))
    monkeypatch.setitem(sys.modules, "exllamav3", SimpleNamespace(
        Cache = cache, Generator = generator, Config = SimpleNamespace(from_directory = lambda _: config),
        Model = SimpleNamespace(from_config = lambda _: Net()), Tokenizer = SimpleNamespace(from_config = lambda _: None)))
    monkeypatch.setattr(golem_exl3, "weigh", lambda *_: replace(GLM, state = GIB))
    monkeypatch.setattr(golem_exl3, "card_memory", lambda *_: (CARD, 0))
    monkeypatch.setattr(golem_exl3, "kilobytes", lambda *_: FREE)
    monkeypatch.setattr(golem_exl3, "lockable_ram", lambda: sys.maxsize)
    monkeypatch.setattr(golem_exl3, "hide_control_tokens", lambda _: None)

    def load(engine, parallel = 2, others = (0, 0), ram_experts_gib = 40, replicas = {}, ratios = (), op = "load",
             device_cache_experts = 0, vram_experts_frac = 1.0, prefill_ubatch = 2048, fit = None, **card):
        def room(available, lockable, experts, state):
            return min(ram_experts_gib * GIB or experts, experts), max(2 * GIB, 2 * state), []

        return getattr(engine, op)("m", "", None, ctx = 4096, device_cache_experts = device_cache_experts,
                                   vram_experts_frac = vram_experts_frac, vram_reserve = 2 * GIB,
                                   cache_types = "f16/f16", prefill_ubatch = prefill_ubatch, coresident = False,
                                   parallel = parallel, others = others, replicas = replicas, ratios = ratios,
                                   host = 3 * GIB, fit = fit or room, **card)
    return made, config, load


def test_the_page_cache_is_dropped_for_the_weights_only(tmp_path, monkeypatch):
    for name in ("a.safetensors", "b.safetensors", "config.json"):
        (tmp_path / name).write_bytes(b"x")
    dropped = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, start, length, advice: dropped.append(
        (os.path.basename(os.readlink(f"/proc/self/fd/{fd}")), start, length, advice)))
    golem_exl3.drop_page_cache(str(tmp_path))
    assert sorted(dropped) == [(n, 0, 0, os.POSIX_FADV_DONTNEED) for n in ("a.safetensors", "b.safetensors")]


def test_a_load_turns_cpu_offload_off(fake_fork):
    _, config, load = fake_fork
    config.infer_params.moe_cpu_offload, config.infer_params.moe_cpu_split = 3, 2
    load(golem_exl3.Engine())
    assert (config.infer_params.moe_cpu_offload, config.infer_params.moe_cpu_split) == (0, 0)


def test_a_plan_sizes_the_model_without_loading_it(fake_fork):
    made, config, load = fake_fork
    made["error"] = RuntimeError("weights must not load")
    engine = golem_exl3.Engine()
    reply = load(engine, op = "plan")
    weights = replace(GLM, state = GIB)
    per_layer = reply.pop("per_layer")
    assert 0 < per_layer < weights.count
    assert reply == dict(total = CARD, others = 0, reserve = 2 * GIB, driver = golem_exl3.DRIVER,
                         work = golem_exl3.work_bytes(4096, 2048), other_weights = weights.other, state = 2 * GIB,
                         experts_vram = per_layer * weights.layers * golem_exl3.slot_size(weights), count = weights.count,
                         pool = 40 * GIB, snapshots = 4 * GIB, host = 3 * GIB, notes = [])
    assert made["closed"] and engine.models == {} and "generator" not in made


def test_plan_takes_what_load_takes_and_another_card():
    load, plan = (inspect.signature(f).parameters for f in (golem_exl3.Engine.load, golem_exl3.Engine.plan))
    assert {name: p for name, p in plan.items() if name in load} == dict(load)
    assert {name: p.default for name, p in plan.items() if name not in load} == dict(vram_total = None, vram_experts = None)


def test_a_plan_for_another_card_ignores_the_desktop_but_not_other_instances(fake_fork, monkeypatch):
    _, _, load = fake_fork
    monkeypatch.setattr(golem_exl3, "card_memory", lambda *_: (CARD, 5 * GIB))
    plan = lambda **card: load(golem_exl3.Engine(), 1, op = "plan", **card)
    here, small = plan(), plan(vram_total = 16 * GIB)
    assert (here["total"], here["others"]) == (CARD, 5 * GIB)
    assert (small["total"], small["others"]) == (16 * GIB, 0)
    assert small["per_layer"] < here["per_layer"]
    assert plan(vram_total = 16 * GIB, others = (GIB, 0))["others"] == GIB
    with pytest.raises(golem_exl3.Infeasible):
        plan(vram_total = 0)


def test_a_plan_caps_the_bytes_of_the_experts(fake_fork):
    _, _, load = fake_fork
    plan = lambda cap, **more: load(golem_exl3.Engine(), 1, op = "plan", vram_experts = cap, **more)
    layer = GLM.layers * golem_exl3.slot_size(GLM)
    assert plan(4 * GIB)["per_layer"] == 4 * GIB // layer
    assert plan(4 * GIB, device_cache_experts = 20)["per_layer"] == 4 * GIB // layer     # as for GGUF, the cap wins
    assert plan(4 * GIB, vram_experts_frac = 0.5)["per_layer"] == 4 * GIB // layer
    assert plan(0) == plan(None)                                                       # as for GGUF, 0 is no cap
    with pytest.raises(golem_exl3.Infeasible, match = "left for experts"):
        plan(20 * GIB)
    with pytest.raises(golem_exl3.Infeasible, match = "this model needs 7"):
        plan(GIB)
    assert golem_exl3.capped_room(16 * GIB, QWEN4, 20 * GIB) == 16 * GIB               # every expert fits below the cap


def test_a_chunk_below_2048_plans_the_same_bytes(fake_fork):
    _, _, load = fake_fork
    plan = lambda chunk: load(golem_exl3.Engine(), op = "plan", prefill_ubatch = chunk)
    assert plan(512) == plan(2048)
    assert plan(4096)["work"] > plan(2048)["work"]


def test_a_model_that_does_not_fit_is_infeasible(fake_fork):
    _, _, load = fake_fork
    with pytest.raises(golem_exl3.Infeasible) as e:
        load(golem_exl3.Engine(), others = (CARD, 0), op = "plan")
    assert golem_exl3.failure(e.value)["kind"] == "infeasible"
    assert not golem_exl3.failure(e.value)["message"].startswith("Infeasible")


def test_a_load_hands_the_copies_to_the_fork(fake_fork):
    _, config, load = fake_fork
    load(golem_exl3.Engine(), replicas = {"m.safetensors": ["/a", "/b"]})
    assert config.infer_params.moe_stream_replicas == {"m.safetensors": ["/a", "/b"]}


def test_read_paths_needs_a_pool(fake_fork, monkeypatch):
    _, config, load = fake_fork
    load(golem_exl3.Engine(), ram_experts_gib = 0, ratios = [2, 1])
    assert config.infer_params.moe_stream_ratios == [2, 1]
    assert config.infer_params.moe_stream_ram_gib >= 1
    with monkeypatch.context() as m:
        m.setattr(golem_exl3, "card_memory", lambda *_: (1024 * GIB, 0))
        with pytest.raises(ValueError, match = "read_paths needs the RAM expert pool"):
            load(golem_exl3.Engine(), parallel = 1, ratios = [2, 1])


def test_a_failed_load_is_freed_by_the_cleanup(fake_fork):
    made, _, load = fake_fork
    made["error"], engine = RuntimeError("HIP error"), golem_exl3.Engine()
    with pytest.raises(Broken):
        load(engine)
    assert "unloaded" not in made
    engine.recover()
    assert made["unloaded"] and made["closed"] and engine.debris == []


def test_what_other_instances_have_planned_is_left_alone():
    assert golem_exl3.left_by_others(used = 1, free = 80, total = 93, planned = (8, 20)) == (8, 73)
    assert golem_exl3.left_by_others(used = 9, free = 60, total = 93, planned = (8, 20)) == (9, 60)
    assert golem_exl3.left_by_others(used = 1, free = 80, total = 93, planned = (0, 0)) == (1, 80)


def test_a_load_makes_room_for_every_conversation_and_for_other_instances(fake_fork):
    made, config, load = fake_fork
    experts = lambda *args, **more: load(*args, **more) and config.infer_params.moe_stream_vram_gib
    one = experts(golem_exl3.Engine(), 1)
    assert 0.9 < one - experts(golem_exl3.Engine(), 2) < 1.4                # 1 GiB, in whole experts per layer
    assert made["cache"] == dict(max_num_tokens = (4096 + 256) * 2, max_batch_size = 2)
    assert made["generator"]["max_batch_size"] == 2
    assert made["generator"]["cpu_cache_size"] + made["generator"]["recurrent_cache_size"] == 4 * GIB
    assert 3.6 < one - experts(golem_exl3.Engine(), 1, others = (4 * GIB, 0)) < 4.4
    assert load(golem_exl3.Engine())["locked"] == 40 * GIB                  # the pages could not be pinned


def test_a_pool_below_the_forks_minimum_is_refused(fake_fork, monkeypatch):
    _, _, load = fake_fork
    monkeypatch.setattr(golem_exl3, "weigh", lambda *_: replace(GLM, state = GIB, largest = 13_315_596))
    with pytest.raises(ValueError, match = "of 1.00 GiB is below the 1.19 GiB"):
        load(golem_exl3.Engine(), ram_experts_gib = 1)
    load(golem_exl3.Engine(), ram_experts_gib = 2)


def test_a_load_reports_what_it_needs(fake_fork, monkeypatch):
    _, _, load = fake_fork
    limits, weighed, split = [], [], []
    sys.modules["torch"].cuda.set_per_process_memory_fraction = limits.append
    monkeypatch.setattr(golem_exl3, "weigh", lambda *a: weighed.append(a[3]) or replace(GLM, state = GIB))
    monkeypatch.setattr(golem_exl3, "split_snapshots", lambda s, w: split.append(w.state) or (s, 0))
    reply = load(golem_exl3.Engine(), 2, (4 * GIB, 0))
    assert weighed == [2] and split == [2 * GIB]
    assert limits == [(CARD - 4 * GIB - 2 * GIB - golem_exl3.DRIVER) / CARD]
    assert reply["vram"] == golem_exl3.DRIVER + golem_exl3.work_bytes(4096, 2048) + 2 * GIB
    assert reply["ram"] == 3 * GIB + 44 * GIB


def test_the_fit_gets_the_free_ram_and_the_models_sizes(fake_fork):
    _, _, load = fake_fork
    asked = []

    def fit(*sizes):
        asked.append(sizes)
        return 40 * GIB, 4 * GIB, ["a note"]

    plan = load(golem_exl3.Engine(), 2, (0, 10 * GIB), op = "plan", fit = fit)
    assert asked == [(FREE - 10 * GIB, sys.maxsize, golem_exl3.whole_pool(replace(GLM, state = GIB)), 2 * GIB)]
    assert (plan["pool"], plan["snapshots"], plan["notes"]) == (40 * GIB, 4 * GIB, ["a note"])
    load(golem_exl3.Engine(), 2, (0, 100 * GIB), op = "plan", fit = fit)
    assert asked[-1][0] == 0


def test_a_request_becomes_a_job_with_its_own_id(monkeypatch):
    class Penalty:
        pass

    made, grammar = [], SimpleNamespace(failed = None)
    monkeypatch.setitem(sys.modules, "exllamav3", SimpleNamespace(Job = lambda **k: made.append(k) or SimpleNamespace(**k)))
    monkeypatch.setitem(sys.modules, "exllamav3.generator.sampler", SimpleNamespace(
        ComboSampler = lambda **_: SimpleNamespace(steps = [Penalty(), object()])))
    monkeypatch.setitem(sys.modules, "exllamav3.generator.sampler.custom", SimpleNamespace(SS_PresFreqP = Penalty))
    monkeypatch.setattr(golem_exl3, "tool_filter", lambda *_, **__: grammar)
    monkeypatch.setattr(golem_exl3, "grammar_vocabulary", lambda _: "words")
    engine = golem_exl3.Engine()
    tokenizer = SimpleNamespace(encode = lambda *_, **__: SimpleNamespace(shape = (1, 90)))
    engine.models["m"] = golem_exl3.Loaded(None, tokenizer, Generator(), 100, [7], 0)
    request = dict(id = 3, model = "m", prompt = "p", max_tokens = 50, stop = ["x", ""], seed = 11, temperature = 0.5,
                   top_p = 0.9, top_k = 4, frequency_penalty = 0.1, presence_penalty = 0.2,
                   tool_grammar = dict(grammar = "g", trigger = "t", prefix = ""))
    engine.start(request)
    job, running = made[0], engine.running[3]
    assert (job["identifier"], job["max_new_tokens"], job["seed"]) == (3, 10, 11)       # what is left of ctx
    assert job["stop_conditions"] == [7, "x"] and job["filters"] == [grammar]
    assert (running.grammar, running.model, running.prompt_tokens, len(running.penalties)) == (grammar, "m", 90, 1)
    assert job["min_new_tokens"] == 0 and running.steps is None
    seen = []
    monkeypatch.setattr(golem_exl3, "recorded", lambda sampler, skip, steps: seen.append((skip, steps)) or "recorded")
    for rid, asked, skip in ((5, {}, []), (6, dict(ignore_eos = True), [7])):
        engine.start({**request, "id": rid, "parity": True, **asked})
        assert made[-1]["min_new_tokens"] == (10 if asked else 0)       # the fork samples no end token before that
        assert made[-1]["sampler"] == "recorded" and seen[-1] == (skip, []) and engine.running.pop(rid).steps == []
    engine.models["m"].ctx = 90
    with pytest.raises(Overflow):
        engine.start({**request, "id": 4})
    assert list(engine.running) == [3]


def test_only_a_request_that_asked_gets_its_steps():
    ended = [dict(text(rid), eos = True, eos_reason = "max_new_tokens", new_tokens = 1) for rid in (0, 1)]
    engine, out = running_engine(Generator(ended)), []
    engine.running[0].steps = [(4, 2.5, 1.0)]
    engine.advance(lambda **event: out.append(event))
    ends = [event for event in out if event["event"] == "done"]
    assert ends[0]["steps"] == [(4, 2.5, 1.0)] and "steps" not in ends[1]


def test_an_unload_frees_the_model(monkeypatch):
    calls = []
    note = lambda name: lambda *_: calls.append(name)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda = SimpleNamespace(
        empty_cache = note("empty"), is_initialized = lambda: False)))
    engine = golem_exl3.Engine()
    net = SimpleNamespace(unload = note("unload"), config = SimpleNamespace(stc = SimpleNamespace(close = note("files"))))
    engine.generator = SimpleNamespace(close = note("generator"))
    engine.models["m"] = golem_exl3.Loaded(net, None, engine.generator, 0, [], 0)
    engine.unload("m")
    assert calls == ["generator", "unload", "files", "empty"] and engine.models == {} and engine.generator is None


def test_the_cleanup_notices_a_dead_card(monkeypatch):
    def recover(message):
        def zeros(*_, **__):
            raise RuntimeError(message)
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(zeros = zeros, cuda = SimpleNamespace(
            empty_cache = lambda: None, is_initialized = lambda: True)))
        golem_exl3.Engine().recover()

    recover("HIP out of memory")
    with pytest.raises(RuntimeError, match = "HIP error"):
        recover("HIP error")


def test_a_shortage_in_a_load_is_not_fatal():
    e = RuntimeError("HIP out of memory")
    with pytest.raises(RuntimeError) as raised:
        golem_exl3.Engine().load_failed(None, None, e)
    assert raised.value is e


def test_abandoned_jobs_leave_the_generator():
    generator = Generator(OutOfMemoryError("x"))
    engine = running_engine(generator)
    generator.pending_jobs = [engine.running[1].job]
    generator.pagetable.reset_page_table = lambda: setattr(generator.pagetable, "access_serial", 0)
    advance(engine)
    assert generator.active_jobs == generator.pending_jobs == []
    assert (generator.pagetable.access_serial, generator.pagetable.last_defrag_serial) == (7, 7)


def test_a_finished_request_carries_its_models_tiers(monkeypatch):
    ended = dict(text(0), eos = True, eos_reason = "end_filter", new_tokens = 3)
    engine, out = running_engine(Generator([ended])), []
    engine.running[0].model = "m"
    monkeypatch.setattr(engine, "tiers", lambda model: f"tiers of {model}")
    engine.advance(lambda **event: out.append(event))
    assert out[1]["tiers"] == "tiers of m"


def test_only_pinned_pages_count_as_locked():
    tier = lambda pinned: SimpleNamespace(arena = SimpleNamespace(pinned = pinned))
    assert golem_exl3.locked_bytes(10, 5, tier(True)) == 15
    assert golem_exl3.locked_bytes(10, 5, tier(False)) == 10
    assert golem_exl3.locked_bytes(10, 0, None) == 10


def test_the_tiers_are_the_forks_counts():
    stats = dict(needed = 10, vram_hits = 7, ram_hits = 2, disk_reads = 3, copies = 4)
    stream = SimpleNamespace(ram_of = {1: 1, 2: 2}, num_ram = 36, stats = stats, read_bytes = [8, 4], count_reads = lambda: None)
    torch = SimpleNamespace(cuda = SimpleNamespace(mem_get_info = lambda _: (1, 4)))
    assert golem_exl3.Engine.read_tiers(torch, 32, stream) == dict(
        vram_free = 1, vram_total = 4, ram_fill = 0.5, experts = dict(needed = 10, vram_hits = 7, ram_hits = 2, disk_reads = 3, read_bytes = [8, 4]))
    whole = golem_exl3.Engine.read_tiers(torch, 32, None)
    assert whole["experts"] is None and whole["ram_fill"] is None


def test_slots_and_the_whole_pool_fit_the_largest_expert():
    mixed = Weights(0, 0, 0, experts = 4 * 1000 + 4 * 9000, layers = 2, count = 4, largest = 9000)
    assert golem_exl3.slot_size(mixed) >= 9000
    assert golem_exl3.whole_pool(mixed) == (8 + 32) * 16384        # 9000 B from any offset in a page, in whole pages


exl3_env = pytest.mark.skipif(os.environ.get("GOLEM_EXL3_TESTS") != "1",
                              reason = "set GOLEM_EXL3_TESTS=1 and run in the exl3 environment")


@exl3_env
def test_every_sample_is_recorded_with_its_two_largest_logits():
    import torch
    nan, steps = math.nan, []
    sampler = golem_exl3.recorded(SimpleNamespace(forward = lambda logits: logits.argmax(-1)), [], steps)
    for row in ([1.0, 7.5, 3.0], [-1.0, -5.0, -9.0], [5.0, 5.0, 3.0]):
        assert sampler.forward(torch.tensor([[row]])).item() == steps[-1][0]
    assert steps == [(1, 7.5, 3.0), (0, -1.0, -5.0), (0, 5.0, 5.0)]
    skipping = SimpleNamespace(forward = lambda logits, **_: torch.tensor([[2]]))
    logits = torch.tensor([[[1.0, 9.0, 3.0, nan]]])
    golem_exl3.recorded(skipping, [1], steps).forward(logits)
    assert steps[-1] == (2, 3.0, 1.0) and logits[0, 0, 1] == 9
    skipping = SimpleNamespace(forward = lambda logits, **_: torch.tensor([[2]]))
    golem_exl3.recorded(skipping, [], steps).forward(torch.full((1, 1, 4), nan), logit_mask = None)
    assert steps[-1] == (2, None, None)
    json.loads(json.dumps(steps), parse_constant = pytest.fail)     # golem's end reads no NaN or Infinity


def stream_over(paths, lost = ()):
    """An `ExpertStream` with one 5,000-byte expert, copied at `paths`, and only what `_read` uses"""
    import mmap
    from exllamav3.modules.expert_stream import ExpertStream
    stream = ExpertStream.__new__(ExpertStream)
    stream.fds = {path: os.open(path, os.O_WRONLY if path in lost else os.O_RDONLY) for path in paths}
    handles = tuple((stream.fds[path], path) for path in paths)
    orders = tuple(handles[i:] + handles[:i] for i in range(len(handles)))
    stream.num_experts, stream.spans, stream.where = 1, [5000], [[(orders, 100)]]
    stream.lost, stream.local, stream.ratios = {}, threading.local(), []
    stream.ram_stride = 12288
    stream.ram_view = memoryview(mmap.mmap(-1, stream.ram_stride))
    return stream


def copies(tmp_path, *fills):
    paths = []
    for i, fill in enumerate(fills):
        paths.append(str(tmp_path / f"copy{i}"))
        with open(paths[-1], "wb") as f:
            f.write(bytes([fill]) * 8192)
    return paths


@exl3_env
def test_each_reader_reads_its_own_copy(tmp_path):
    stream = stream_over(copies(tmp_path, 1, 2))
    for copy in (0, 1):
        stream.local.copy = copy
        stream._read(0, 0)
        assert stream.ram_view[100] == copy + 1


@exl3_env
def test_a_lost_copy_is_read_from_the_other_and_left_out(tmp_path, capsys):
    paths = copies(tmp_path, 1, 2)
    stream = stream_over(paths, lost = paths[:1])         # reading a write-only file fails
    stream._read(0, 0)
    assert stream.ram_view[100] == 2 and stream.lost.keys() == {paths[0]}
    stream._read(0, 0)
    assert capsys.readouterr().err.count(paths[0]) == 1


@exl3_env
def test_a_truncated_copy_is_read_from_the_other(tmp_path):
    paths = copies(tmp_path, 1, 2)
    stream = stream_over(paths)
    os.truncate(paths[0], 0)
    stream._read(0, 0)
    assert stream.ram_view[100] == 2 and stream.lost.keys() == {paths[0]}


@exl3_env
def test_with_every_copy_lost_the_read_fails(tmp_path):
    from exllamav3.modules.expert_stream import ExpertReadError
    paths = copies(tmp_path, 1, 2)
    stream = stream_over(paths, lost = paths)
    for _ in range(2):
        with pytest.raises(ExpertReadError, match = "expert 0") as raised:
            stream._read(0, 0)
        assert all(path in str(raised.value) for path in paths)
    assert stream.lost == {}                             # no copy read it, so none is singled out


@exl3_env
def test_a_copy_left_out_is_still_read_when_the_others_fail(tmp_path):
    paths = copies(tmp_path, 1, 2)
    stream = stream_over(paths, lost = paths[:1])
    stream.lost = {paths[1]: math.inf}
    stream._read(0, 0)
    assert stream.ram_view[100] == 2 and stream.lost.keys() == {paths[0]}


@exl3_env
def test_a_copy_left_out_is_not_read_again(tmp_path):
    paths = copies(tmp_path, 1, 2)
    stream = stream_over(paths)
    stream.lost, read, seen = {paths[0]: math.inf}, stream._read_once, []
    stream._read_once = lambda gid, ram_slot, fd, start: (seen.append(fd), read(gid, ram_slot, fd, start))
    stream._read(0, 0)
    assert seen == [stream.fds[paths[1]]]


@exl3_env
def test_a_copy_left_out_is_tried_again_later(tmp_path):
    paths = copies(tmp_path, 1, 2)
    stream = stream_over(paths)
    stream.lost = {paths[0]: 0}                            # its time to be tried has come
    stream._read(0, 0)
    assert stream.ram_view[100] == 1 and stream.lost == {}


@exl3_env
def test_a_copy_that_fails_again_waits_again(tmp_path, capsys):
    paths = copies(tmp_path, 1, 2)
    stream = stream_over(paths, lost = paths[:1])
    stream.lost = {paths[0]: 0}
    stream._read(0, 0)
    assert stream.ram_view[100] == 2 and stream.lost[paths[0]] > 0
    assert not capsys.readouterr().err                    # logged when it was first left out

@exl3_env
def test_one_passing_error_leaves_no_copy_out(tmp_path):
    stream = stream_over(copies(tmp_path, 1, 2))
    read, errors = stream._read_once, [OSError(5, "Input/output error")]

    def flaky(*a):
        if errors:
            raise errors.pop()
        read(*a)

    stream._read_once = flaky
    stream._read(0, 0)
    assert stream.ram_view[100] == 1 and stream.lost == {}


@exl3_env
def test_the_readers_are_shared_by_the_copies():
    from collections import Counter
    from exllamav3.modules.expert_stream import READERS, reader_pool
    pool, local = reader_pool(2)
    together = threading.Barrier(READERS)

    def copy():
        together.wait(10)
        return local.copy

    with pool:
        found = Counter(f.result() for f in [pool.submit(copy) for _ in range(READERS)])
    assert found == {0: READERS // 2, 1: READERS // 2}


def two_copy_stream(monkeypatch, tmp_path, listed, ratios = ()):
    """A real `ExpertStream` over two experts of `m.safetensors`; the manifest lists `listed` in `copy0` and `copy1`,
    whose bytes are 1 and 2"""
    import mmap
    import torch
    from exllamav3.modules import expert_stream as es
    dirs = []
    for i in (0, 1):
        dirs.append(tmp_path / f"copy{i}")
        dirs[-1].mkdir()
        (dirs[-1] / "m.safetensors").write_bytes(bytes([i + 1]) * 16384)

    def arena(size, *_, **__):
        return SimpleNamespace(tensor = torch.empty(1), map = mmap.mmap(-1, size), close = lambda: None)

    monkeypatch.setattr(es, "ROCM", True)
    monkeypatch.setattr(es, "RECON_FOLDED", True)
    monkeypatch.setattr(es, "PinnedArena", arena)
    monkeypatch.setattr(es, "prepare_host_lock", lambda *_: None)
    monkeypatch.setattr(es, "lock_host_tensors", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *_: SimpleNamespace(synchronize = lambda: None))
    monkeypatch.setattr(es.ExpertStream, "_locate",
                        lambda self, keys: (str(dirs[0] / "m.safetensors"), 100 + 8192 * int(keys[0][-1]), 5000, ()))
    monkeypatch.setattr(es.ExpertStream, "_slot_linears", lambda *_: ([], [], []))
    config = SimpleNamespace(
        num_hidden_layers = 1, stc = SimpleNamespace(has_tensor = lambda _: True),
        infer_params = SimpleNamespace(moe_stream_replicas = {listed: [str(d) for d in dirs]}, moe_stream_ratios = ratios))
    experts = [SimpleNamespace(key = f"layers.0.experts.{i}") for i in range(2)]
    module = SimpleNamespace(key = "layers.0", config = config, num_experts = 2, gates = experts, ups = experts,
                             downs = experts, modules = [], num_local_experts = 2, routing_first = 0, routing_last = 2)
    stream = es.ExpertStream(module, "cpu", 2 * 5120, 96 * 12288)
    return stream, module, [str(d / "m.safetensors") for d in dirs]


@exl3_env
def test_reads_follow_the_ratios(monkeypatch, tmp_path):
    stream, module, _ = two_copy_stream(monkeypatch, tmp_path, "m.safetensors", ratios = [2, 1])
    stream.add_layer(module)
    got = []
    for _ in range(30):
        slot = stream._start_read(0, False)
        stream.ram_read[slot].result()
        got.append(stream.ram_view[slot * stream.ram_stride + 100])     # the copy's fill byte
    assert got.count(1) == 20 and got.count(2) == 10
    stream.count_reads()
    assert stream.read_bytes == [20 * 5000, 10 * 5000]


@exl3_env
def test_the_share_of_a_lost_copy_is_read_from_the_other(monkeypatch, tmp_path):
    stream, module, paths = two_copy_stream(monkeypatch, tmp_path, "m.safetensors", ratios = [2, 1])
    stream.add_layer(module)
    write_only = os.open(paths[0], os.O_WRONLY)           # reading it fails
    os.dup2(write_only, stream.fds[paths[0]])
    os.close(write_only)
    for _ in range(3):
        slot = stream._start_read(0, False)
        stream.ram_read[slot].result()
        assert stream.ram_view[slot * stream.ram_stride + 100] == 2
    assert stream.lost.keys() == {paths[0]}
    stream.count_reads()
    assert stream.read_bytes == [0, 3 * 5000]


@exl3_env
def test_every_read_is_counted_once_whether_or_not_it_is_used(monkeypatch, tmp_path):
    stream, module, _ = two_copy_stream(monkeypatch, tmp_path, "m.safetensors", ratios = [1, 1])
    stream.add_layer(module)
    used, guess = stream._start_read(0, False), stream._start_read(1, False)
    stream._finish_read(0, used)
    stream.ram_read[guess].result()
    stream.free_ram.append(used)
    stream._start_read(0, False)                        # the finished read's slot again
    stream.ram_read[used].result()
    stream.count_reads()
    stream.count_reads()
    assert stream._finish_read(1, guess) is None
    assert sum(stream.read_bytes) == 3 * 5000

    reused = stream._start_read(0, False)               # an unused read, when its slot is reused
    stream.ram_read[reused].result()
    stream.free_ram.append(reused)
    stream._start_read(1, False)
    assert sum(stream.read_bytes) == 4 * 5000
    stream._reset()                                     # and one nothing has looked at
    assert sum(stream.read_bytes) == 5 * 5000

    real = stream._read_once
    def fail(*a):
        raise OSError(5, "Input/output error")
    stream._read_once = fail
    failed = stream._start_read(0, False)
    assert stream.ram_read[failed].exception() is not None
    stream.count_reads()
    assert stream._finish_read(0, failed) is not None
    stream._read_once = real
    assert sum(stream.read_bytes) == 5 * 5000


@exl3_env
def test_every_copy_is_read_with_o_direct(monkeypatch, tmp_path):
    import fcntl
    stream, module, _ = two_copy_stream(monkeypatch, tmp_path, "m.safetensors", ratios = [2, 1])
    stream.add_layer(module)
    assert len(stream.fds) == 2
    assert all(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT for fd in stream.fds.values())


@exl3_env
def test_a_layer_opens_every_copy_and_reads_from_each(monkeypatch, tmp_path):
    stream, module, paths = two_copy_stream(monkeypatch, tmp_path, "m.safetensors")
    stream.add_layer(module)
    assert stream.copies == 2 and sorted(stream.fds) == paths
    assert [[path for _, path in orders[0]] for orders, _ in stream.where[0]] == [paths] * 2
    for copy in (0, 1):
        stream.local.copy = copy
        stream._read(1, 0)
        assert stream.ram_view[100] == copy + 1
    for _ in range(2):                                  # also with the pool `_reset` makes
        together = threading.Barrier(es_readers())

        def read(slot):
            together.wait(10)
            stream._read(0, slot)
            return int(stream.ram_view[slot * stream.ram_stride + 100])

        assert {f.result() for f in [stream.readers.submit(read, i) for i in range(es_readers())]} == {1, 2}
        stream._reset()
    stream.remove_layer(0)


def es_readers():
    from exllamav3.modules.expert_stream import READERS
    return READERS


@exl3_env
def test_a_shard_the_manifest_does_not_list_is_refused(monkeypatch, tmp_path):
    stream, module, _ = two_copy_stream(monkeypatch, tmp_path, "other.safetensors")
    with pytest.raises(AssertionError, match = "does not list m.safetensors"):
        stream.add_layer(module)


@exl3_env
def test_a_model_with_two_expert_sizes_is_weighed_by_the_largest(tmp_path):
    import torch
    from exllamav3.loader.safetensors import SafetensorsCollection
    from safetensors.torch import save_file
    tensors = {"layers.0.norm.weight": torch.zeros(100, dtype = torch.uint8)}
    for layer, size in (("layers.0", 1000), ("layers.1", 3000), ("mtp.0", 10000)):
        for expert in range(4):
            for part in ("w1", "w2", "w3"):
                tensors[f"{layer}.ffn.experts.{expert}.{part}.trellis"] = torch.zeros(size, dtype = torch.uint8)
    save_file(tensors, tmp_path / "model.safetensors")

    class Model(list):                  # the text model: it has no module over `mtp.`
        modules = property(lambda self: self)

    model = Model(SimpleNamespace(key = f"layers.{i}", caps = {}) for i in range(2))
    cache = SimpleNamespace(layers = {}, recurrent_layers = {})
    weights = golem_exl3.weigh(SimpleNamespace(stc = SafetensorsCollection(str(tmp_path))), model, cache, 1)
    assert (weights.layers, weights.count, weights.largest) == (2, 4, 9000)
    assert (weights.experts, weights.other) == (4 * 3000 + 4 * 9000, 100)
    room = 3 * weights.layers * golem_exl3.slot_size(weights)
    assert experts_per_layer(room, weights, 0, 1.0) == (3, None)


@exl3_env
def test_the_engram_rows_are_not_weighed_as_weights_on_the_card(tmp_path):
    import torch
    from exllamav3.loader.safetensors import SafetensorsCollection
    from safetensors.torch import save_file
    (tmp_path / "model").mkdir()
    (tmp_path / "engram").mkdir()
    save_file({"layers.1.norm.weight": torch.zeros(100, dtype = torch.uint8),
               "layers.1.engram.wkv.weight": torch.zeros(10, dtype = torch.uint8)}, tmp_path / "model" / "a.safetensors")
    save_file({f"layers.1.engram.embed.{n}": torch.zeros(5000, dtype = torch.uint8) for n in ("weight", "scale")},
              tmp_path / "engram" / "b.safetensors")

    class Model(list):                  # the rows' module is inside the layer
        modules = property(lambda self: self[:1])

    model = Model([SimpleNamespace(key = "layers.1", caps = {}),
                   SimpleNamespace(key = "layers.1.engram.embed", caps = {"prefer_cpu": True})])
    cache = SimpleNamespace(layers = {}, recurrent_layers = {})
    config = SimpleNamespace(stc = SafetensorsCollection(str(tmp_path / "model")))
    assert golem_exl3.weigh(config, model, cache, 1).other == 110
    config.stc = SafetensorsCollection(str(tmp_path / "model"))     # listing caches the keys
    golem_exl3.add_engram(config.stc, SafetensorsCollection(str(tmp_path / "engram")))
    assert golem_exl3.weigh(config, model, cache, 1).other == 110
    assert config.stc.get_tensor_size("layers.1.engram.embed.weight") == 5000


@exl3_env
def test_a_tool_call_grammar_starts_at_the_dsml_token():
    import torch
    from llguidance import LLTokenizer, TokenizerWrapper
    mark, eos = 256, 257

    class Vocabulary:
        eos_token_id, bos_token_id, special_token_ids = eos, None, [eos]
        tokens = [bytes([i]) for i in range(256)] + ["｜DSML｜".encode(), b"<eos>"]

        def __call__(self, text):
            text = text.decode() if isinstance(text, bytes) else text
            ids = []
            for i, part in enumerate(text.split("｜DSML｜")):
                ids += [mark] * bool(i) + list(part.encode())
            return ids

    vocabulary = LLTokenizer(TokenizerWrapper(Vocabulary()), eos_token = [eos])
    tokenizer = SimpleNamespace(
        encode = lambda text, **_: torch.tensor([Vocabulary()(text)]),
        tokenizer = SimpleNamespace(get_added_tokens_decoder = lambda: {mark: None}))
    calls = golem_exl3.tool_filter(tokenizer, vocabulary, 'root ::= "<｜DSML｜ calls>"', "<｜DSML｜ calls>", "")
    assert calls.trigger_token == ord(" ")
    calls._journal = []
    for token in [ord(" "), ord("<"), mark, ord("<"), ord(" ")]:
        calls.feed(token)
        assert not calls.is_active                                  # `｜DSML｜` or the next token alone is prose
    calls._journal = [(0, ord(".")), (0, mark)]                     # `<` came as part of the token before the mark
    calls.feed(ord(" "))
    assert calls.is_active
    for token in b"calls>":
        mask = calls.get_next_logit_mask()[0].tolist()
        assert [i for i in range(258) if mask[i >> 5] >> (i & 31) & 1] == [token]
        calls.accept_token(token)
    assert calls.is_completed()


def test_models_with_one_cache_type():
    assert golem_exl3.one_type(SimpleNamespace(kv_lora_rank = 512))
    assert golem_exl3.one_type(SimpleNamespace(compress_ratios = [0, 2]))
    assert not golem_exl3.one_type(SimpleNamespace())


def test_only_the_engram_rows_are_taken_from_the_original_shards():
    stc = SimpleNamespace(tensor_file_map = {"layers.1.engram.wkv.weight": "exl3"}, file_headers = {"exl3": 1},
                          handles = {"exl3": None})
    names = ("embed.weight", "embed.scale", "wkv.weight", "wkv.scale")
    extra = SimpleNamespace(tensor_file_map = {f"layers.1.engram.{n}": "deepseek" for n in names},
                            file_headers = {"deepseek": 2})
    golem_exl3.add_engram(stc, extra)
    assert stc.tensor_file_map == {"layers.1.engram.wkv.weight": "exl3", "layers.1.engram.embed.weight": "deepseek",
                                   "layers.1.engram.embed.scale": "deepseek"}
    assert stc.file_headers["deepseek"] == 2 and stc.handles["deepseek"] is None


def test_a_tool_call_triggers_on_its_one_added_token():
    assert golem_exl3.trigger_at([7], {}) == 0
    assert golem_exl3.trigger_at([60, 128825, 900, 62], {128825: None}) == 1
    with pytest.raises(golem_exl3.Refused, match = "one token"):
        golem_exl3.trigger_at([60, 61], {})
