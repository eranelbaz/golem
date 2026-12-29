#!/usr/bin/env python3
"""End-to-end check of exl3 mode on the GPU: output, speed, tools, cancel, long context, model switch, memory, shutdown.

usage: exl3-serve-check.py <golem> <GLM EXL3 folder> <Qwen4 EXL3 folder> <reference text> <vram_reserve_gib> <new log>
Kills golem at once if it takes more than half of the reserve or the card cannot be read. Stops after the first run
with a failure; a failed soak check does not skip the other soak phase.
<log>.card has a reading per second and the results, <log>.kernel the kernel's messages.
EXL3_CHECK_ORDER=beside-first measures an answer beside a long prompt before the answer alone.
EXL3_CHECK_SOAK=<seconds> adds a soak run at the end; it needs several hours for its 25 rounds with unloads.
"""
import contextlib
import glob
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:18253"
PROMPT = ("Write a detailed technical explanation of how a modern database engine executes a SQL query, "
          "from parsing through planning, optimization and execution, with examples.")
WEATHER = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
SLOWEST = 10.5      # tok/s; the fork alone gave 11.67 and 11.68 with the settings of the first run
failures = []
notes = None        # <log>.card


def read(path):
    with open(path) as f:
        return f.read().strip()


CARD = max(glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"), key = lambda path: int(read(path)))
CARD = os.path.dirname(CARD)


def card(which = "used"):
    return int(read(f"{CARD}/mem_info_vram_{which}")) / 2**30


def own_vram(pid):
    total = 0
    for path in glob.glob(f"/sys/class/kfd/kfd/proc/{pid}/vram_*"):
        with contextlib.suppress(OSError):                  # the process has just ended
            total += int(read(path))
    return total / 2**30


def ram_free():
    return int(re.search(r"MemAvailable:\s+(\d+)", read("/proc/meminfo"))[1]) / 2**20


def sensor(name, unit):
    return int(read(glob.glob(f"{CARD}/hwmon/hwmon*/{name}")[0])) // unit


def note(text):
    notes.write(f"{time.strftime('%T')} {text}\n")
    notes.flush()


def say(text):
    print(text, flush = True)
    note(text)


def check(ok, what):
    say(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def post(timeout = 600, **body):
    body = {"model": "glm", "temperature": 0, **body}
    request = urllib.request.Request(f"{URL}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout = timeout)


def ask(text, **body):
    start = time.time()
    with post(messages = [{"role": "user", "content": text}], **body) as r:
        answer = json.load(r)
    return answer["choices"][0], answer["usage"], time.time() - start


def said(choice):
    message = choice["message"]
    return (message.get("reasoning_content") or "") + (message.get("content") or "")


def capital(what, **body):
    choice, _, took = ask("What is the capital of France? Answer in one word.", max_tokens = 400, **body)
    check("Paris" in said(choice), f"{what}: {took:.1f} s, card {card():.2f} GiB")


def interrupted():
    """A request that is still being answered; keep the result until golem is stopped"""
    response = post(messages = [{"role": "user", "content": PROMPT}], max_tokens = 2000, stream = True)
    for line in response:
        if line.startswith(b"data: {"):
            delta = (json.loads(line[6:]).get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                return response
    raise RuntimeError("a streamed answer ended without text")


class Golem:
    """`golem serve` in its own systemd scope and instance registry, watched for memory"""

    def __init__(self, program, reserve, log, models, settings, ram = "60G", stop = signal.SIGTERM, runtime = 1500, own = False):
        self.stop, self.log = stop, log
        self.own, self.own_peak = own, 0
        self.limit, self.reserve, self.peak = card("total") - reserve / 2, reserve, 0
        self.before, self.ram_before = card(), ram_free()
        if self.before >= 2:
            sys.exit(f"the GPU is not free: {self.before:.2f} GiB in use")
        self.config = tempfile.TemporaryDirectory()
        with open(os.path.join(self.config.name, "golem.toml"), "w") as f:
            f.write(f'mode = "exl3"\nport = 18253\nvram_reserve_gib = {reserve}\n{settings}\n')
            f.writelines(f'[models.{name}]\npath = "{path}"\n' for name, path in models.items())
        self.env = {k: v for k, v in os.environ.items() if k not in ("GOLEM_HOST", "LD_LIBRARY_PATH")}
        self.env.update(GOLEM_CONFIG_DIR = self.config.name, HIP_VISIBLE_DEVICES = "0")
        # Every step execs the next, so this PID is golem's. setpriv: golem dies with this script, however that ends
        self.command = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={ram}", "-p", "MemorySwapMax=0",
                        "-p", f"RuntimeMaxSec={runtime}", "setpriv", "--pdeathsig", "KILL",
                        "env", f"XDG_RUNTIME_DIR={self.config.name}", f"XDG_STATE_HOME={self.config.name}", program, "serve"]

    def watch(self):
        try:
            while self.process.poll() is None:
                self.peak = max(self.peak, card())
                self.own_peak = max(self.own_peak, own_vram(self.process.pid))
                if self.peak > self.limit:
                    break
                time.sleep(0.1)
        finally:
            self.process.kill()

    def record(self):
        """Apart from `watch`: a slow disk must not hold up the guard"""
        while self.process.poll() is None:
            note(f"vram {card():.2f} GiB, golem's {own_vram(self.process.pid):.2f}, "
                 f"busy {read(f'{CARD}/gpu_busy_percent')}%, junction {sensor('temp2_input', 1000)} C, "
                 f"power {sensor('power1_average', 1000000)} W, ram free {ram_free():.1f} GiB")
            os.fsync(notes.fileno())
            os.fsync(self.log.fileno())
            time.sleep(1)

    def __enter__(self):
        self.process = subprocess.Popen(self.command, env = self.env, stdout = self.log, stderr = self.log,
                                        start_new_session = True)       # Ctrl-C reaches it through __exit__ only
        try:
            self.threads = [threading.Thread(target = work, daemon = True) for work in (self.watch, self.record)]
            for thread in self.threads:
                thread.start()
            end = time.time() + 120                     # golem listens once Python has loaded PyTorch
            while time.time() < end and self.process.poll() is None:
                try:
                    urllib.request.urlopen(f"{URL}/health", timeout = 5).read()
                    return self
                except OSError:
                    time.sleep(0.1)
            sys.exit("golem did not start: see the log")
        except BaseException:
            self.process.kill()
            raise

    def __exit__(self, *_):
        start = time.time()
        self.process.send_signal(self.stop)
        try:
            code = self.process.wait(130)                   # golem allows itself 120 s
        except subprocess.TimeoutExpired:
            self.process.kill()
            code = "killed"
        for thread in self.threads:
            thread.join(10)
        self.config.cleanup()
        check(code == 0, f"{self.stop.name}: exit {code} after {time.time() - start:.1f} s")
        if self.process.poll() is None:
            sys.exit("golem is still alive after SIGKILL: do not start anything on the GPU")
        time.sleep(3)
        peak = self.own_peak if self.own else self.peak
        check(0 < peak <= card("total") - self.reserve, f"{'golem' if self.own else 'card'} peak {peak:.2f} of {card('total'):.2f} GiB, {self.reserve} reserved")
        if self.own:
            say(f"card peak {self.peak:.2f} GiB, after exit {card():.2f}, before {self.before:.2f}")
        else:
            check(card() < self.before + 0.3, f"card after exit {card():.2f} GiB, before {self.before:.2f}")
        check(ram_free() > self.ram_before - 4, f"RAM free after exit {ram_free():.1f} GiB, before {self.ram_before:.1f}")

    def last(self, field):
        """A figure of the last answer, from golem's log"""
        return float(re.findall(rf'{field}\W+([\d.]+)', read(self.log.name))[-1])

    def experts_per_layer(self):
        """Of the last load"""
        return int(re.findall(r"(\d+) of \d+ experts per layer", read(self.log.name))[-1])


def speed(golem, expected):
    for run in ("cold", "warm"):
        choice, usage, _ = ask(PROMPT, max_tokens = 128)
        check((choice["message"].get("reasoning_content") or "").strip() == expected, f"{run}: same text as the fork alone")
        check((usage["prompt_tokens"], usage["completion_tokens"]) == (40, 128), f"{run}: {usage}")
        check(golem.last("gen_tok_s") >= SLOWEST, f"{run}: {golem.last('gen_tok_s')} tok/s")


def everything(golem, ctx, gguf):
    with urllib.request.urlopen(f"{URL}/v1/models", timeout = 5) as r:
        served = {m["id"]: m["max_input_tokens"] for m in json.load(r)["data"]}
    check(served == {"glm": ctx, "qwen4": ctx}, f"served: {served}; {gguf} is skipped")

    interrupted().close()
    _, _, took = ask("Say hi.", max_tokens = 4)
    check(took < 30, f"next request {took:.1f} s after a disconnect")

    for choice in ("auto", "required", {"type": "function", "function": {"name": "get_weather"}}):
        answer, _, _ = ask("What is the weather in Paris?", max_tokens = 600, tools = WEATHER, tool_choice = choice)
        calls = answer["message"].get("tool_calls") or []
        good = [c for c in calls if c["function"]["name"] == "get_weather" and "Paris" in json.loads(c["function"]["arguments"])["city"]]
        check(answer["finish_reason"] == "tool_calls" and good, f"tool_choice {choice}: {calls}")

    story = "".join(f"Line {i}: the {i % 97}th lamp is lit.\n" for i in range(1200))
    waits = []
    for line in (1000, 900):
        try:
            answer, usage, _ = ask(f"{story}Which lamp is lit on line {line}?", max_tokens = 400)
        except urllib.error.HTTPError as e:
            check(False, f"a long prompt gives {e.code}: {e.read().decode()[:300]}")
            capital("the next request after that failure")
            return
        waits.append(golem.last("prefill_s"))
        check(f"{line % 97}th" in said(answer) and usage["prompt_tokens"] > 10000,
              f"line {line} of {usage['prompt_tokens']} prompt tokens: {waits[-1]:.1f} s to the first token, card {card():.2f} GiB")
    check(waits[1] < waits[0] / 3, "the second question reuses the text of the first")

    try:
        ask("Another text.\n" + story, timeout = 3)
        check(False, "a long prompt was answered within 3 s")
    except urllib.error.HTTPError as e:
        check(False, f"a long prompt gives {e.code}")
    except (TimeoutError, urllib.error.URLError):
        pass
    _, _, took = ask("Say hi.", max_tokens = 4)
    check(took < 60, f"next request {took:.1f} s after a disconnect during a long prompt")

    try:
        ask("word " * (ctx + 100))
        check(False, "a prompt above the context was accepted")
    except urllib.error.HTTPError as e:
        check(e.code == 400, f"a prompt above the context gives {e.code}")

    for name in ("qwen4", "glm"):
        capital(f"switch to {name}", model = name)


class Answer:
    """A long streamed answer; `times` has one entry per piece received"""

    def __init__(self):
        self.times, self.ended = [], False
        self.response = post(messages = [{"role": "user", "content": PROMPT}], max_tokens = 4000, stream = True)
        self.thread = threading.Thread(target = self.read, daemon = True)
        self.thread.start()
        end = time.time() + 120
        while len(self.times) < 20 and time.time() < end:
            time.sleep(0.1)

    def read(self):
        with contextlib.suppress(OSError, ValueError, AttributeError):      # the last: closed while reading
            for line in self.response:
                if line.startswith(b"data: {"):
                    delta = (json.loads(line[6:]).get("choices") or [{}])[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        self.times.append(time.time())
        self.ended = True

    def pieces(self, start, end):
        return sum(start <= t < end for t in self.times)

    def rate(self, start, end):
        return self.pieces(start, end) / (end - start)

    def worst_gap(self, start, end):
        inside = [start, *(t for t in self.times if start <= t < end), end]
        return max(b - a for a, b in zip(inside, inside[1:]))


def experts():
    """{source: experts so far}, as of the last finished request"""
    ask("Say hi.", max_tokens = 4)
    with urllib.request.urlopen(f"{URL}/metrics", timeout = 5) as r:
        found = re.findall(r'golem_exl3_experts_total\{source="(\w+)"\} (\d+)', r.read().decode())
    return {source: int(n) for source, n in found}


# Varied text: one repeated word would use the same few experts over and over
TEXT = read(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "tech-design.md"))[:90_000]


def beside(golem, run, chunk):
    """`chunk`: prompt tokens per step while an answer runs"""
    answer, moved = Answer(), {}                            # moved: (experts brought into VRAM, answer pieces) of each leg
    try:
        def leg(name, work):
            before, start = experts(), time.time()
            end = work(start)
            after = experts()
            moved[name] = sum(after[s] - before[s] for s in ("ram", "disk")), answer.pieces(start, time.time())
            say(f"{run} {name}: {answer.rate(start, end):.2f} pieces/s, worst gap {answer.worst_gap(start, end):.1f} s, "
                f"{end - start:.1f} s, {moved[name][0]} experts brought into VRAM")

        def alone(start):
            time.sleep(60)
            return time.time()

        def together(start):
            _, usage, _ = ask(f"Text {run}.\n{TEXT}", max_tokens = 4, timeout = 1800)
            end = start + golem.last("prefill_s")           # the last log line is the long prompt's
            tokens["prompt"] = usage["prompt_tokens"]
            check(not answer.ended and answer.times[-1] > end, f"{run}: the answer ran through the whole prompt load")
            check(tokens["prompt"] >= 20_000, f"{run}: {tokens['prompt']} prompt tokens")
            return end

        tokens = {}
        legs = [("alone", alone), ("beside a prompt", together)]
        for each in legs[::-1] if os.environ.get("EXL3_CHECK_ORDER") == "beside-first" else legs:
            leg(*each)
        check(not answer.ended, f"{run}: the answer was still going at the end")
        (own, alone_pieces), (both, pieces) = moved["alone"], moved["beside a prompt"]
        prompts = both - own * pieces / max(1, alone_pieces)            # less what the answer itself brings in
        check(prompts > tokens["prompt"] / chunk * 42 * 288 / 2, f"{run}: the prompt brought in {prompts:.0f} experts")
    finally:
        answer.response.close()


def two_at_once():
    """Each answer must come from its own text, with its own token count"""
    def request(step):
        story = "".join(f"Line {i}: the {i * step % 97}th lamp is lit.\n" for i in range(550 + 10 * step))
        choice, usage, _ = ask(f"{story}Which lamp is lit on line 500?", max_tokens = 400)
        return said(choice), usage["prompt_tokens"]

    with ThreadPoolExecutor(2) as pool:
        together = list(pool.map(request, (5, 11)))
    for step, (text, tokens) in zip((5, 11), together):
        check(f"{500 * step % 97}th" in text, f"two at once: line 500 is the {500 * step % 97}th")
        _, alone = request(step)
        check(tokens == alone, f"two at once: {tokens} prompt tokens, alone {alone}")


def usage_now(golem):
    """(golem's VRAM, RSS) in GiB"""
    return own_vram(golem.process.pid), int(re.search(r"VmRSS:\s+(\d+)", read(f"/proc/{golem.process.pid}/status"))[1]) / 2**20


def mixed_round(golem, n, unload):
    """What a busy server sees: two requests, a tool call beside an answer, a disconnect, a prompt that is too long"""
    answer, start = Answer(), time.time()
    ask(f"Round {n}.\n{TEXT[n * 997 % 40_000 :][:40_000]}", max_tokens = 16)
    choice, _, _ = ask("What is the weather in Paris?", max_tokens = 600, tools = WEATHER, tool_choice = "required")
    calls = choice["message"].get("tool_calls") or []
    check(any("Paris" in c["function"]["arguments"] for c in calls), f"round {n}: a tool call beside an answer: {calls}")
    check(answer.pieces(start, time.time()) >= 20 and not answer.ended, f"round {n}: the answer ran beside the others")
    answer.response.close()
    try:
        ask("word " * 40_000)
        check(False, "a prompt above the context was accepted")
    except urllib.error.HTTPError as e:
        check(e.code == 400, f"round {n}: a prompt above the context gives {e.code}")
    left = None
    if unload:
        time.sleep(90)                                      # idle_unload_min = 1
        left = own_vram(golem.process.pid)
        # 2.04 to 2.25 GiB was measured over 30 unloads, most of it the driver's
        check(0 < left < 2.5, f"round {n}: idle unload: golem holds {left:.2f} GiB")
    capital(f"round {n}")
    return left


def soak(golem, seconds, unload):
    start, seen, layers, known = time.time(), [], [], len(failures)
    while time.time() < start + seconds and len(failures) == known:
        try:
            left = mixed_round(golem, len(seen), unload)
            layers.append(golem.experts_per_layer())
            seen.append((*usage_now(golem), *([left] if unload else [])))
        except (OSError, ValueError, IndexError, http.client.HTTPException) as e:    # IndexError: no such line in the log
            check(False, f"round {len(seen)}: {type(e).__name__}: {e}")
    took = time.time() - start
    seen, layers = seen[5:], layers[5:]                     # pools and kernel caches fill first
    check(len(seen) >= 20, f"{len(seen)} rounds")
    if len(seen) < 20:
        return
    check(all(min(row) > 0 for row in seen), "golem's own VRAM was read in every round")
    limits = (("VRAM", 0.2), ("RSS", 1), ("VRAM after unload", 0.05))
    for i, (what, limit) in enumerate(limits[:len(seen[0])]):
        first, last = (sorted(row[i] for row in part)[5] for part in (seen[:10], seen[-10:]))
        check(last - first < limit, f"{what} grew {last - first:.2f} GiB in {len(seen)} rounds over {took:.0f} s")
        if last - first >= limit:       # one step or steady growth? Other programs change the experts a reload takes
            say(f"{what} by round (experts per layer): " + " ".join(f"{row[i]:.3f}({n})" for row, n in zip(seen, layers)))


def idle(before):
    capital("defaults, q8_0 cache")
    time.sleep(80)
    check(card() < before + 1.5, f"idle unload: card {card():.2f} GiB, before {before:.2f}")
    capital("after the idle unload")


def passed():
    if failures:
        sys.exit(f"{len(failures)} failed: the runs after this one were not started")


def main():
    global notes
    program, glm, qwen4, reference, reserve, log_path = sys.argv[1:]
    text = read(reference)
    expected = text[text.index("The user"):].strip()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    with contextlib.ExitStack() as stack:
        log = stack.enter_context(open(log_path, "x"))
        notes = stack.enter_context(open(f"{log_path}.card", "x"))
        stack.push(lambda kind, e, _: e and note(f"stopped: {kind.__name__}: {e}"))
        kernel = subprocess.Popen(["setpriv", "--pdeathsig", "KILL", "journalctl", "-kf", "-n", "0"], stdout = stack.enter_context(open(f"{log_path}.kernel", "x")))
        stack.callback(kernel.kill)
        say("== the fork's own test settings: 7 GiB of slots")
        with Golem(program, float(reserve), log, {"glm": glm}, "ctx = 4096\nram_experts_gib = 40\ndevice_cache_experts = 22") as golem:
            speed(golem, expected)
        passed()
        say("== VRAM golem derives, long context")
        with Golem(program, float(reserve), log, {"glm": glm, "qwen4": qwen4, "gguf": "/skipped.gguf"},
                   "ctx = 131072\nram_experts_gib = 40\nprefill_stream = true") as golem:
            everything(golem, 131072, "gguf")
        passed()
        say("== two requests at once")
        os.environ["GOLEM_ALLOW_PARALLEL"] = "1"
        for chunk, setting in ((1024, "prefill_stream = true"), (256, "")):     # half of 2,048, and of the default 512
            with Golem(program, float(reserve), log, {"glm": glm},
                       f"ctx = 32768\nram_experts_gib = 40\nparallel = 2\n{setting}", runtime = 7200) as golem:
                for run in ("cold", "warm"):                # another first line, so no page is reused
                    beside(golem, f"{run}, chunks of {chunk}", chunk)
                two_at_once()
            passed()
        del os.environ["GOLEM_ALLOW_PARALLEL"]
        # The derived pool is up to 75% of free RAM: about 70 GiB in all.
        say("== RAM golem derives too, idle unload, Ctrl-C during an answer")
        with Golem(program, float(reserve), log, {"glm": glm}, 'ctx = 4096\nidle_unload_min = 1\ncache_type_k = "q8_0"\n'
                   'cache_type_v = "q8_0"', ram = "74G", stop = signal.SIGINT) as golem:
            idle(golem.before)
            answering = interrupted()
        answering.close()
        passed()
        if seconds := int(os.environ.get("EXL3_CHECK_SOAK", 0)):
            say("== soak")
            os.environ["GOLEM_ALLOW_PARALLEL"] = "1"
            for unload, share in ((True, 0.3), (False, 0.7)):
                settings = "ctx = 32768\nram_experts_gib = 40\nparallel = 2\nprefill_stream = true"
                with Golem(program, float(reserve), log, {"glm": glm}, settings + "\nidle_unload_min = 1" * unload,
                           runtime = seconds + 3600, own = True) as golem:
                    soak(golem, seconds * share, unload)
            passed()


main()
