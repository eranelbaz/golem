"""The EXL3 engine loop golem runs inside its own process in exl3 mode.

One JSON object per line over a socket; the other end is crates/golem-server/src/worker/exl3.rs.
"""
import contextlib
import gc
import glob
import json
import math
import os
import re
import resource
import select
import socket
import sys
import traceback
from dataclasses import dataclass, replace
from types import SimpleNamespace

GIB = 2**30
PAGE = 256                      # exllamav3's cache page, in tokens
# Sized with GLM-5.3-Flash EXL3 2.5bpw at ctx 4096 and prompts of up to 2,618 tokens; DRIVER at ctx 131072 and 15,350
DRIVER = 3 * GIB // 2           # driver memory PyTorch does not count
WORK = 5 * GIB // 2             # PyTorch work buffers per 2,048-token prompt chunk
HOST = 4 * GIB                  # RAM of the process besides pool and saved state
RAM_HEADROOM = 4 * GIB          # as golem's GGUF RAM rule
PENALTY_TOKENS = 64             # generated tokens the penalties look at, as golem's GGUF sampler
GRAMMAR_ITEMS = 500_000         # llguidance's default of 50,000 is too low for golem's tool-call grammars
CACHE_BITS = {"q8_0": 8, "q5_0": 5, "q4_0": 4}
TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>")       # PARSER_TAGS in golem-engine's session.rs


class Overflow(Exception):
    def __init__(self, prompt_tokens, ctx):
        super().__init__(prompt_tokens, ctx)
        self.prompt_tokens, self.ctx = prompt_tokens, ctx


class Broken(Exception):
    """The engine failed in a way later requests would meet too"""


class Lost(Exception):
    """A model file cannot be read any more"""


class Refused(Exception):
    """This request cannot be served; the next one can"""


class Infeasible(ValueError):
    """The model does not fit this machine with these settings"""


def out_of_memory(e):
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


def failure(e):
    """The reply to a request that ended in `e`. Its kind: `fatal`, later requests would fail too; `storage`, a model
    file is gone; `memory`; `infeasible`, the model does not fit; `invalid`, it would fail again; or `request`, only this
    one is affected"""
    kind = ("fatal" if isinstance(e, Broken) else "storage" if isinstance(e, Lost) else
            "infeasible" if isinstance(e, Infeasible) else
            "invalid" if isinstance(e, Refused) else "memory" if out_of_memory(e) else "request")
    known = isinstance(e, (Broken, Lost, Refused, Infeasible))
    return dict(event = "error", kind = kind, message = str(e) if known else f"{type(e).__name__}: {e}")


@dataclass
class Weights:
    """Bytes of one model on the card, and how its experts are laid out"""
    other: int                  # weights that are not experts
    state: int                  # one full conversation
    recurrent: int              # the part of it that is not K/V
    experts: int
    layers: int                 # with experts
    count: int                  # experts per layer
    largest: int                # bytes of one expert

    def times(self, parallel):
        """The same model holding `parallel` conversations"""
        return replace(self, state = self.state * parallel, recurrent = self.recurrent * parallel)


class Lines:
    """JSON lines from a socket, with a check that does not block"""

    def __init__(self, sock):
        self.sock, self.data, self.closed = sock, b"", False

    def _receive(self):
        chunk = self.sock.recv(1 << 16)
        self.closed = not chunk
        self.data += chunk

    def poll(self):
        """A whole message is waiting, or the other end is gone"""
        while b"\n" not in self.data and not self.closed and select.select([self.sock], [], [], 0)[0]:
            self._receive()
        return self.closed or b"\n" in self.data

    def next(self):
        while b"\n" not in self.data:
            if self.closed:
                return None
            self._receive()
        line, self.data = self.data.split(b"\n", 1)
        return json.loads(line)


def read(path):
    with open(path) as f:
        return f.read()


def kilobytes(path, field):
    return next(int(line.split()[1]) * 1024 for line in read(path).splitlines() if line.startswith(field))


def card_memory(domain, bus, device):
    """(total, used by other programs) of the card at a PCI address, from the kernel"""
    folder = f"/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{device:02x}.0"
    total, used = (int(read(f"{folder}/mem_info_vram_{what}")) for what in ("total", "used"))
    for node in glob.glob("/sys/class/kfd/kfd/topology/nodes/*"):
        place = dict(line.split() for line in read(f"{node}/properties").splitlines())
        if (int(place["domain"]), int(place["location_id"])) == (domain, bus << 8 | device << 3):
            own = f"/sys/class/kfd/kfd/proc/{os.getpid()}/vram_{read(f'{node}/gpu_id').strip()}"
            if os.path.exists(own):
                used -= int(read(own))
    return total, used


def log(text, out):
    """Golem's output may be a closed pipe or a full disk, which must not fail a load or a request"""
    with contextlib.suppress(OSError, ValueError):
        print(text, file = out, flush = True)


def drop_page_cache(folder):
    """The fork's loader reads through the page cache, where expert bytes must not stay"""
    for path in glob.glob(f"{glob.escape(folder)}/*.safetensors"):
        with open(path, "rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def lockable_ram():
    """RAM this process may still lock, less the margin exllamav3 asks for"""
    limit = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    if limit == resource.RLIM_INFINITY:
        return sys.maxsize
    return max(0, limit - kilobytes("/proc/self/status", "VmLck") - (64 << 20))


def default_reserve(total):
    """golem_plan::default_vram_reserve"""
    return max(3 * GIB // 2, total // 100 * 6)


def left_by_others(used, free, total, planned):
    """(VRAM to count as used by others, RAM to count as free): golem instances may not use yet what they planned"""
    vram, ram = planned
    return max(used, vram), min(free, total - ram)


def work_bytes(ctx, chunk):
    # 4 bytes per ctx and chunk token, as GGUF's measured buffers grow (T8_MEASURED): 1 GiB more at ctx 131072
    return (WORK + 4 * ctx * 2048) * max(chunk, 2048) // 2048


def expert_room(total, others, reserve, loaded, weights, ctx, chunk):
    """Bytes left on the card for a model's experts; `loaded` is what other models hold"""
    return total - others - reserve - DRIVER - work_bytes(ctx, chunk) - loaded - weights.other - weights.state


def slot_size(weights):
    """At least the fork's slot: the largest expert, padded to 256 bytes"""
    return (weights.largest + 511) // 256 * 256


def least_experts(weights):
    """The fork's minimum per layer: one layer of experts, over all layers"""
    return min(weights.count, -(-weights.count // weights.layers))


def capped_room(room, weights, cap):
    """The part of `room` that `golem plan --vram-experts-gib` leaves. As for GGUF, a cap that does not fit is an error"""
    layer = weights.layers * slot_size(weights)
    if min(cap, weights.count * layer) > room:
        raise Infeasible(f"--vram-experts-gib {cap / GIB:g} is more than the {max(0, room) / GIB:.2f} GiB left for experts")
    if cap // layer < least_experts(weights):
        raise Infeasible(f"--vram-experts-gib {cap / GIB:g} holds {cap // layer} experts per layer, "
                         f"this model needs {least_experts(weights)}")
    return min(cap, room)


def experts_per_layer(room, weights, wanted, frac):
    """(device_cache_experts to run with, why it is not the wanted number)"""
    size = weights.layers * slot_size(weights)
    fits = max(0, min(weights.count, room // size))
    least = least_experts(weights)
    share = fits if wanted else max(0, min(weights.count, int(room * frac) // size))
    if share < least:
        raise Infeasible(f"at most {share} experts per layer fit in the free VRAM less vram_reserve_gib, "
                         f"this model needs {least}; lower ctx or vram_reserve_gib, or raise vram_experts_frac")
    if not wanted:
        return share, None
    if wanted < least:
        return least, f"the exl3 engine needs {least}"
    return min(wanted, fits), f"only {fits} fit" if fits < min(wanted, weights.count) else None


def ram_slot(weights):
    """The fork's slot in RAM: whole pages around the largest expert"""
    return (weights.largest + 2 * 4096 - 1) // 4096 * 4096


def whole_pool(weights):
    """RAM that holds every expert, and the fork's 32 staging slots"""
    return (weights.layers * weights.count + 32) * ram_slot(weights)


def least_pool(weights):
    """The fork's minimum: the staging slots and 64 experts, the most one decode call takes"""
    return (32 + 64) * ram_slot(weights)


def split_ram(available, lockable, experts, wanted_gib, snapshot_ram, state, overcommit):
    """(expert pool, saved state, notes) in bytes, by golem's rules for GGUF: `fit_ram`, `suggest_pool_gib` and
    `preflight_mlock` in golem-cli's engine/gguf/config.rs. `experts` is 0 for a model that is on the card whole"""
    snapshots = max(2 * GIB, 2 * state) if snapshot_ram is None else snapshot_ram
    if 0 < snapshots < state:
        raise Infeasible(f"snapshot_ram_gib is below one full conversation per parallel request ({state / GIB:.2f} GiB); "
                         "raise it, or 0 for none")
    pool = 0
    if experts and wanted_gib:
        pool = min(wanted_gib * GIB, experts)
        if pool + snapshots > lockable:
            raise Infeasible(f"ram_experts_gib {wanted_gib} and {snapshots / GIB:.1f} GiB of saved state are above the limit "
                             f"for locked memory ({lockable / GIB:.1f} GiB): raise it (ulimit -l, LimitMEMLOCK) or lower them")
    elif experts:
        if lockable - snapshots < GIB:
            raise Infeasible(f"the limit for locked memory ({lockable / GIB:.1f} GiB) leaves no room for an expert pool next to "
                             f"{snapshots / GIB:.1f} GiB of saved state: raise it (ulimit -l, LimitMEMLOCK)")
        pool = min(available * 3 // 4, lockable - snapshots, experts // GIB * GIB + GIB)
        pool = min(max(0, pool) // GIB * GIB, experts)
    if overcommit:
        return pool, snapshots, []
    budget = available - RAM_HEADROOM - HOST
    if snapshot_ram is None and pool + snapshots > budget:
        snapshots = max(state, budget - pool)
    notes = []
    if pool + snapshots > budget:
        room = max(0, budget - snapshots) // GIB * GIB if experts else 0
        notes.append(f"RAM short: expert pool shrunk {pool / GIB:.0f} -> {room / GIB:.0f} GiB")
        pool = room
    if experts and pool < GIB or not experts and snapshots > budget:
        raise Infeasible(f"not enough free RAM: {available / GIB:.1f} GiB, of which {snapshots / GIB:.1f} GiB for saved state")
    return pool, snapshots, notes


def split_snapshots(snapshots, weights):
    """(K/V pages, recurrent checkpoints): a saved conversation needs both"""
    if not snapshots or not weights.recurrent:
        return snapshots, 0
    recurrent = min(snapshots // 2, max(8 * weights.recurrent, snapshots * weights.recurrent // weights.state),
                    snapshots - (weights.state - weights.recurrent))        # always room for one full conversation
    return snapshots - recurrent, recurrent


def locked_bytes(pool, pages, tier):
    """The expert pool, and the saved K/V pages if the fork could pin them"""
    pinned = tier is not None and tier.arena is not None and tier.arena.pinned
    return pool + (pages if pinned else 0)


def cache_options(types, one_type):
    """Arguments for a cache of golem's `k/v` types; `one_type`: the model stores K and V as one"""
    k, v = types.split("/")
    if one_type and k != v:
        raise ValueError(f"this model does not support different cache_type_k ({k}) and cache_type_v ({v})")
    if (k, v) == ("f16", "f16"):
        return {}
    if k not in CACHE_BITS or v not in CACHE_BITS:
        raise ValueError(f"cache_type_k/cache_type_v {types}: exl3 mode takes f16/f16, or any two of {', '.join(CACHE_BITS)}")
    return dict(k_bits = CACHE_BITS[k], v_bits = CACHE_BITS[v])


def one_type(config):
    """MLA and DeepSeek-V4 store K and V as one"""
    return getattr(config, "kv_lora_rank", None) is not None or getattr(config, "compress_ratios", None) is not None


def add_engram(stc, extra):
    """Takes only the Engram rows from DeepSeek's own shards. Their other tensors repeat names of the EXL3 folder,
    or would rescale its weights"""
    for key, filename in extra.tensor_file_map.items():
        if ".engram.embed." in key:
            stc.tensor_file_map[key] = filename
            stc.file_headers[filename] = extra.file_headers[filename]
            stc.handles[filename] = None


def recorded(sampler, skip, steps):
    """`sampler`, which now adds (token, largest logit, second largest) to `steps` with every sample. As for GGUF, the
    tokens in `skip` and NaN never rank; a logit that is not finite is None, which JSON can hold"""
    sample = sampler.forward

    def forward(logits, *args, **kwargs):
        token = sample(logits, *args, **kwargs)     # it masks the padding behind the vocabulary, in place
        ranked = logits.float().flatten().nan_to_num(nan = -math.inf, posinf = math.inf, neginf = -math.inf)
        ranked[skip] = -math.inf
        steps.append((token.item(), *(v if math.isfinite(v) else None for v in ranked.topk(2).values.tolist())))
        return token

    sampler.forward = forward
    return sampler


def finish(result, stop):
    """(finish, completion tokens, index of the stop string) of the generator's last result"""
    reason, tokens = result["eos_reason"], result["new_tokens"]
    if reason == "max_new_tokens":
        return "length", tokens, None
    if reason == "stop_string":
        found = result["eos_triggering_string"]
        held = result.get("held", {}).get("text") or found
        return "stop", tokens, next((i for i, s in enumerate(stop) if s and held.startswith(s)), stop.index(found))
    return "stop", tokens - (reason == "stop_token"), None


def weigh(config, model, cache, parallel):
    host = tuple(module.key + "." for module in model if module.caps.get("prefer_cpu"))
    sizes = {key: config.stc.get_tensor_size(key)
             for module in model.modules for key in config.stc.list_tensors(module.key) if not key.startswith(host)}
    experts = {key: size for key, size in sizes.items() if ".experts." in key}
    per_expert = {}
    for key, size in experts.items():
        layer, rest = key.split(".experts.")
        name = layer, rest.split(".")[0]
        per_expert[name] = per_expert.get(name, 0) + size
    recurrent = int(sum(layer.storage_size() for layer in cache.recurrent_layers.values())) // parallel
    return Weights(
        other = sum(sizes.values()) - sum(experts.values()),
        state = int(sum(layer.storage_size() for layer in cache.layers.values())) // parallel + recurrent,
        recurrent = recurrent,
        experts = sum(experts.values()),
        layers = len({layer for layer, _ in per_expert}),
        count = len({expert for _, expert in per_expert}),
        largest = max(per_expert.values(), default = 0))


def hide_control_tokens(tokenizer):
    """Control tokens produce no text, except the tags golem's output parser reads. By their look too, as the GGUF
    converter does (`does_token_look_special`): GLM's <|begin_of_box|> is not marked special"""
    pieces = tokenizer.get_id_to_piece_list(True)
    for token, added in tokenizer.tokenizer.get_added_tokens_decoder().items():
        control = added.special or re.fullmatch(r"<\|.*\|>|<｜.*｜>|<unused.*>", added.content)
        if control and added.content not in TAGS:
            pieces[token] = tokenizer.extended_id_to_piece[token] = ""      # the latter for text decoded again


def grammar_vocabulary(tokenizer):
    """The tokens for llguidance as the text they stand for: golem's grammars spell tags like <tool_call> as text,
    while llguidance hides special tokens from text rules. Only the end tokens stay special"""
    from llguidance import LLTokenizer, TokenizerWrapper
    ends = list(tokenizer.config.eos_token_id_list)
    base = LLTokenizer(tokenizer.tokenizer.to_str(), eos_token = ends)
    added = tokenizer.tokenizer.get_added_tokens_decoder()

    class Vocabulary:
        eos_token_id, bos_token_id, special_token_ids = ends[0], None, ends
        tokens = [added[i].content.encode() if i in added and i not in ends else base.decode_bytes([i])
                  for i in range(base.vocab_size)]

        def __call__(self, text):
            text = text.decode() if isinstance(text, bytes) else text
            return tokenizer.encode(text, encode_special_tokens = True)[0].tolist()

    return LLTokenizer(TokenizerWrapper(Vocabulary()), eos_token = ends)


GBNF = re.compile(r'"(?:\\.|[^"\\])*"|\[(?:\\.|[^\]\\])*\]|[A-Za-z0-9-]+|::=|\{\d+(?:,\d*)?\}|[()|*+?.]|\S')
ESCAPE = re.compile(r"\\(?:x(..)|u(.{4})|U(.{8})|(.))|(.)", re.S)


def characters(text):
    """(code point, was it escaped) of the inside of a GBNF literal or character class"""
    for x, u, long, short, plain in ESCAPE.findall(text):
        if code := x or u or long:
            yield int(code, 16), True
        else:
            yield ord({"n": "\n", "r": "\r", "t": "\t"}.get(short, short) or plain), bool(short)


def character_class(text):
    """The regex for a GBNF character class"""
    inside = text[1:-1]
    found = list(characters(inside.removeprefix("^")))
    parts = [f"\\x{{{c:x}}}" if escaped or c != ord("-") or i in (0, len(found) - 1) else "-"
             for i, (c, escaped) in enumerate(found)]
    return f"/[{'^' if inside.startswith('^') else ''}{''.join(parts)}]/"


def parse_grammar(text):
    """{rule: alternatives} of a GBNF grammar. An alternative is a list of (atom, repetition), an atom a rule's name,
    a single character as llguidance writes it, or alternatives"""
    tokens = GBNF.findall(text)
    at = 0

    def alternatives():
        nonlocal at
        found = [[]]
        while at < len(tokens) and tokens[at] != ")" and tokens[at + 1 : at + 2] != ["::="]:
            token, at = tokens[at], at + 1
            if token == "|":
                found.append([])
            elif token[0] == '"':
                literal = [(json.dumps(chr(c)), "") for c, _ in characters(token[1:-1])] or [('""', "")]
                repeated = at < len(tokens) and tokens[at][0] in "*+?{"         # as a whole, not its last character
                found[-1] += [([literal], "")] if repeated else literal
            elif token[0] == "[":
                found[-1].append((character_class(token), ""))
            elif token == ".":
                found[-1].append(("/(?s:.)/", ""))
            elif token == "(":
                found[-1].append((alternatives(), ""))
                at += 1
            elif token[0] in "*+?{" and found[-1]:
                atom, before = found[-1].pop()
                if before:                              # `[a-z]+?` repeats what is repeated already
                    atom = [[(atom, before)]]
                found[-1].append((atom, re.sub(r"^\{(\d+)\}$", r"{\1,\1}", token)))
            elif token[0].isalnum():
                found[-1].append((token, ""))
            else:
                raise Refused(f"tool-call grammar: unexpected {token!r}")
        return found

    rules = {}
    while at < len(tokens):
        name, at = tokens[at], at + 2
        rules[name] = alternatives()
    return rules


def left_recursive(rules):
    """Turns llama.cpp's text scanners around, in place. It writes them one rule per state, `state ::= [c] next | ...`.
    llguidance keeps every such rule open until the text ends, so its work grows with each character of reasoning;
    `next ::= state [c] | ...` closes them as it goes. A scanner in `root` also takes in what comes before it, or it
    would be open once per place it can start at"""
    def names(alternatives):
        for atom, _ in (item for alternative in alternatives for item in alternative):
            yield from names(atom) if isinstance(atom, list) else [atom]

    scanners = {}
    for name in rules:
        if family := re.fullmatch(r"((?:until|ac)-\d+)(?:-\d+)?", name):
            scanners.setdefault(family[1], {})[name] = rules[name]
    used = [name for rule, body in rules.items() if not re.match(r"(until|ac)-\d", rule) for name in names(body)]
    for scanner, states in scanners.items():
        before = []
        root = rules["root"][0]
        if len(rules["root"]) == 1 and used.count(scanner) == 1 and (scanner, "") in root:
            place = root.index((scanner, ""))
            before, root[:place] = root[:place], []
        into, ends, queue = {scanner: [before]}, [], [scanner]
        for state in queue:                             # only the states that can be reached
            for step in states[state]:
                following = step[1][0] if len(step) > 1 else None
                item = [(f"{state}-at", ""), *step[:1]]
                if following is None:
                    ends.append(item)
                    continue
                if following not in into:
                    into[following] = []
                    queue.append(following)
                into[following].append(item)
        for state in states:
            del rules[state]
        rules[scanner] = ends
        rules.update((f"{state}-at", steps) for state, steps in into.items())


def lark(grammar):
    """`grammar`, which is llama.cpp's GBNF, in llguidance's own syntax, one character at a time. llguidance's
    converter joins characters into longer tokens, and its lexer then takes the longest one that fits and never goes
    back: it would refuse the argument `output_mode` next to a number `offset`"""
    rules = parse_grammar(grammar)
    left_recursive(rules)
    numbers = {name: "start" if name == "root" else f"r{i}" for i, name in enumerate(rules)}
    lines = []

    def write(name, alternatives):
        def item(atom, repetition):
            if isinstance(atom, list):
                atom, inner = f"g{len(lines)}", atom
                lines.append("")                        # keeps the name unique
                write(atom, inner)
            return numbers.get(atom, atom) + repetition

        lines.append(f"{name}: " + " | ".join(" ".join(item(*i) for i in a) or '""' for a in alternatives))

    for name, alternatives in rules.items():
        write(numbers[name], alternatives)
    return "%llguidance {}\n" + "\n".join(filter(None, lines)) + "\n"


def trigger_at(ids, added):
    """Which token of the trigger text starts the grammar: its only one, or its only added one (｜DSML｜)"""
    marks = [0] if len(ids) == 1 else [i for i, token in enumerate(ids) if token in added]
    if len(marks) != 1:
        raise Refused("tool calls: the trigger is not one token of this model")
    return marks[0]


def tool_filter(tokenizer, vocabulary, grammar, trigger, prefix):
    """Constrains sampling to golem's tool-call grammar: from the `trigger` tag on, or from the start when there is
    none, after `prefix`, which the prompt already holds"""
    import numpy as np
    import torch
    from exllamav3.generator.filter import Filter
    from llguidance import LLMatcher, LLParserLimits
    first = tokenizer.encode(trigger.strip() or prefix, encode_special_tokens = True)[0].tolist()
    at = trigger_at(first, tokenizer.tokenizer.get_added_tokens_decoder()) if trigger else 0
    if trigger:
        # The grammar holds the text before the token too. An added token alone, as ｜DSML｜, also turns up in prose:
        # the token after it has to follow
        first = first[: at + 2]
        at = len(first) - 1
    limits = LLParserLimits(max_items_in_row = GRAMMAR_ITEMS, step_max_items = GRAMMAR_ITEMS)
    matcher = LLMatcher(vocabulary, lark(grammar), limits = limits)
    mask = np.empty(((vocabulary.vocab_size + 31) // 32,), dtype = np.int32)

    class ToolCalls(Filter):
        failed = None                               # `iterate` could not say whose exception it is

        def check(self):
            if self.failed is None and matcher.is_error():
                self.failed = f"tool-call grammar: {matcher.get_error().splitlines()[0]}"

        def feed(self, token):
            # only the added token before it: the tokenizer merges `<` with the text before, as `.<`
            alone = at and [t for _, t in self._journal[-1:]] != first[at - 1 : at]
            if not self.is_active and token == self.trigger_token and alone:
                self._journal.append((0, token))            # FJ_PASS
                return False
            return super().feed(token)

        def reset(self):
            matcher.reset()
            matcher.consume_tokens(first)
            self.check()

        def accept_token(self, token):
            if self.failed is None:
                matcher.consume_token(token)
                self.check()

        def get_next_logit_mask(self):
            if self.failed is None:
                matcher.unsafe_compute_mask_ptr(mask.ctypes.data, mask.nbytes)
                self.check()
            if self.failed is not None:
                mask.fill(-1)                       # anything: the request is cancelled after this step
            return torch.from_numpy(mask).unsqueeze(0)

        def is_completed(self):
            return self.failed is None and matcher.is_stopped()     # a failed matcher counts as stopped too

    result = ToolCalls(tokenizer, first[at] if trigger else None, None, True)
    result.check()
    result.reset()
    if result.failed:
        raise Refused(result.failed)
    return result


@dataclass
class Loaded:
    model: object
    tokenizer: object
    generator: object
    ctx: int
    eos: list
    ram: int                        # the pool and the saved state
    vocabulary: object = None       # built for the first request with tools


@dataclass
class Running:
    job: object
    stop: list
    prompt_tokens: int
    penalties: list
    grammar: object
    model: str = None
    steps: list = None              # of `recorded`, for a request with `parity`


class Engine:
    def __init__(self):
        self.models, self.running = {}, {}
        self.generator = None           # of the running requests: golem drains before it switches models
        self.debris = []                # (model, config) of failed loads

    def load(self, model, path, engram_dir, ctx, ram_experts_gib, device_cache_experts, vram_experts_frac, vram_reserve,
             cache_types, prefill_ubatch, snapshot_ram, parallel, coresident, overcommit, others, replicas, ratios):
        """`others`: (VRAM, RAM) other golem instances have planned. Returns `notes` on settings that could not be met
        as given, the bytes of RAM `locked`, and the `vram` and `ram` this process needs with all its models"""
        import torch
        from exllamav3 import Generator, Tokenizer

        self.recover()
        s = self.size(path, engram_dir, ctx, ram_experts_gib, device_cache_experts, vram_experts_frac, vram_reserve,
                      cache_types, prefill_ubatch, snapshot_ram, parallel, coresident, overcommit, others, replicas, ratios)
        config, net, cache, ctx, chunk, weights = s.config, s.net, s.cache, s.ctx, s.chunk, s.weights
        total, others, reserve, per_layer, streamed = s.total, s.others, s.reserve, s.per_layer, s.streamed
        pool, snapshots, pages, checkpoints, notes = s.pool, s.snapshots, s.pages, s.checkpoints, s.notes
        params = config.infer_params
        params.moe_stream_vram_gib = per_layer * weights.layers * slot_size(weights) / GIB if streamed else 0
        params.moe_stream_ram_gib = pool / GIB
        # An estimate that is too low then fails the request instead of taking the reserve
        torch.cuda.set_per_process_memory_fraction(max(0.0, total - others - reserve - DRIVER) / total)
        try:
            net.load(device = "cuda:0", max_chunk_size = chunk, progressbar = False)
            tokenizer = Tokenizer.from_config(config)
            hide_control_tokens(tokenizer)
            generator = Generator(model = net, cache = cache, tokenizer = tokenizer, max_batch_size = parallel,
                                  max_chunk_size = chunk, cpu_cache_size = pages, recurrent_cache_size = checkpoints)
        except BaseException as e:
            self.load_failed(net, config, e)
        finally:
            if weights.count and not streamed:
                with contextlib.suppress(OSError):
                    drop_page_cache(path)
        self.models[model] = Loaded(net, tokenizer, generator, ctx, list(config.eos_token_id_list), pool + snapshots)
        log(f"exl3: loaded {model}, ctx {ctx}, {per_layer} of {weights.count} experts per layer in VRAM "
            f"({params.moe_stream_vram_gib:.2f} GiB), RAM pool {pool / GIB:.1f} GiB, saved state {snapshots / GIB:.1f} GiB, "
            f"{others / GIB:.2f} GiB used by other programs, {reserve / GIB:.2f} GiB reserved", sys.stderr)
        # Recurrent checkpoints are ordinary memory
        return dict(notes = notes, locked = locked_bytes(pool, pages, generator.cpu_page_cache),
                    vram = torch.cuda.memory_allocated() + DRIVER + work_bytes(ctx, chunk) + reserve,
                    ram = HOST + sum(loaded.ram for loaded in self.models.values()))

    def plan(self, model, path, engram_dir, ctx, ram_experts_gib, device_cache_experts, vram_experts_frac, vram_reserve,
             cache_types, prefill_ubatch, snapshot_ram, parallel, coresident, overcommit, others, replicas, ratios,
             vram_total = None, vram_experts = None):
        """What `load` would use, in bytes; loads no weights. `vram_total`: on a card of that size, which only other golem
        instances use. `vram_experts`: with at most that much for experts, instead of the settings for it"""
        s = self.size(path, engram_dir, ctx, ram_experts_gib, device_cache_experts, vram_experts_frac, vram_reserve,
                      cache_types, prefill_ubatch, snapshot_ram, parallel, coresident, overcommit, others, replicas, ratios,
                      vram_total, vram_experts)
        s.config.stc.close()
        weights = s.weights
        return dict(total = s.total, others = s.others, reserve = s.reserve, driver = DRIVER,
                    work = work_bytes(s.ctx, s.chunk), other_weights = weights.other,
                    state = weights.times(parallel).state,
                    experts_vram = s.per_layer * weights.layers * slot_size(weights) if weights.count else 0,
                    per_layer = s.per_layer, count = weights.count, pool = s.pool, snapshots = s.snapshots,
                    host = HOST, notes = s.notes)

    def size(self, path, engram_dir, ctx, ram_experts_gib, device_cache_experts, vram_experts_frac, vram_reserve,
             cache_types, prefill_ubatch, snapshot_ram, parallel, coresident, overcommit, others, replicas, ratios,
             vram_total = None, vram_experts = None):
        """What a load of this model takes, without its weights"""
        import torch
        from exllamav3 import Cache, Config, Model
        from exllamav3.cache import CacheLayer_quant

        if not 0 < vram_experts_frac <= 1:
            raise ValueError(f"vram_experts_frac {vram_experts_frac} outside (0, 1]")
        config = Config.from_directory(path)
        if engram_dir:
            from exllamav3.loader.safetensors import SafetensorsCollection
            add_engram(config.stc, SafetensorsCollection(engram_dir))
        options = cache_options(cache_types, one_type(config))
        if options:
            options["layer_type"] = CacheLayer_quant
        config.infer_params.moe_cpu_offload = config.infer_params.moe_cpu_split = 0     # the fork reads them from the environment
        config.infer_params.moe_stream_replicas = replicas
        config.infer_params.moe_stream_ratios = ratios
        net = Model.from_config(config)
        ctx = -(-ctx // PAGE) * PAGE
        chunk = max(PAGE, min(prefill_ubatch, ctx) // PAGE * PAGE)
        # exllamav3 keeps one token back
        cache = Cache(net, max_num_tokens = (ctx + PAGE) * parallel, max_batch_size = parallel, **options)
        weights = weigh(config, net, cache, parallel)
        held = weights.times(parallel)

        place = torch.cuda.get_device_properties(0)
        total, used = card_memory(place.pci_domain_id, place.pci_bus_id, place.pci_device_id)
        if vram_total is not None:
            total, used = vram_total, 0
        others, free = left_by_others(used, kilobytes("/proc/meminfo", "MemAvailable"),
                                      kilobytes("/proc/meminfo", "MemTotal"), others)
        reserve = default_reserve(total) if vram_reserve is None else vram_reserve
        room = expert_room(total, others, reserve, torch.cuda.memory_allocated(), held, ctx, chunk)
        notes = []
        per_layer = weights.count
        if weights.count:
            if vram_experts:
                room, device_cache_experts, vram_experts_frac = capped_room(room, weights, vram_experts), 0, 1.0
            per_layer, why = experts_per_layer(room, weights, device_cache_experts, vram_experts_frac)
            if why:
                notes.append(f"device_cache_experts {device_cache_experts} -> {per_layer}: {why}")
        elif room < 0:
            raise Infeasible(f"the model is {-room / GIB:.1f} GiB too big for the free VRAM less vram_reserve_gib")
        streamed = per_layer < weights.count
        if ratios and not streamed:
            raise ValueError("read_paths needs the RAM expert pool, and this model is on the card whole: remove read_paths")
        if streamed and coresident:
            raise Infeasible("coresident models must fit on the card whole")
        pool, snapshots, short = split_ram(
            free, lockable_ram(), whole_pool(weights) if streamed else 0,
            ram_experts_gib, snapshot_ram, held.state, overcommit)
        notes += short
        if streamed and pool < least_pool(weights):
            raise Infeasible(f"an expert pool of {pool / GIB:.2f} GiB is below the {least_pool(weights) / GIB:.2f} GiB this model "
                             "needs: raise ram_experts_gib or free RAM")
        pages, checkpoints = split_snapshots(snapshots, held)
        return SimpleNamespace(config = config, net = net, cache = cache, ctx = ctx, chunk = chunk, weights = weights,
                               total = total, others = others, reserve = reserve, per_layer = per_layer,
                               streamed = streamed, pool = pool, snapshots = snapshots, pages = pages,
                               checkpoints = checkpoints, notes = notes)

    def load_failed(self, net, config, e):
        """Keeps the half loaded model for `recover`. A fatal answer goes out without it, so nothing is freed before
        golem has its answer; any other error is answered after it (`serve`)"""
        self.debris.append((net, config))
        if isinstance(e, RuntimeError) and "HIP" in str(e) and not out_of_memory(e):
            raise Broken(f"{type(e).__name__}: {e}") from e
        raise e

    def unload(self, model):
        loaded = self.models.pop(model)
        loaded.generator.close()
        loaded.generator = None
        loaded.model.unload()
        loaded.model.config.stc.close()
        del loaded
        self.generator = None
        self.recover()

    def recover(self):
        """Frees what a failed request or a dropped model left in reference cycles; fails if the card is dead"""
        import torch
        while self.debris:
            net, config = self.debris.pop()
            net.unload()
            with contextlib.suppress(OSError):
                drop_page_cache(config.stc.directory)      # `load` did it while the files were still mapped
            config.stc.close()
            del net, config                         # or the collection below would miss them
        gc.collect()
        torch.cuda.empty_cache()
        if torch.cuda.is_initialized():
            try:
                torch.zeros(1, device = "cuda:0").item()
            except Exception as e:
                if not out_of_memory(e):
                    raise

    def close(self):
        for model in list(self.models):
            self.unload(model)

    def start(self, request):
        from exllamav3 import Job
        from exllamav3.generator.sampler import ComboSampler
        from exllamav3.generator.sampler.custom import SS_PresFreqP

        loaded = self.models[request["model"]]
        generator, tokenizer = loaded.generator, loaded.tokenizer
        ids = tokenizer.encode(request["prompt"], encode_special_tokens = True)
        prompt_tokens, stop = ids.shape[-1], request["stop"]
        if prompt_tokens >= loaded.ctx:
            raise Overflow(prompt_tokens, loaded.ctx)
        grammar = None
        if tools := request["tool_grammar"]:
            if loaded.vocabulary is None:
                loaded.vocabulary = grammar_vocabulary(tokenizer)
            grammar = tool_filter(tokenizer, loaded.vocabulary, **tools)
        sampler = ComboSampler(
            temperature = request["temperature"], top_p = request["top_p"], top_k = request["top_k"],
            freq_p = request["frequency_penalty"], pres_p = request["presence_penalty"],
            rep_sustain_range = PENALTY_TOKENS,
            temp_last = True)                           # the order golem's GGUF sampler uses
        penalties = [step for step in sampler.steps if isinstance(step, SS_PresFreqP)]
        ignore_eos, steps = request.get("ignore_eos", False), [] if request.get("parity") else None
        if steps is not None:
            sampler = recorded(sampler, loaded.eos if ignore_eos else [], steps)
        max_new_tokens = min(request["max_tokens"], loaded.ctx - prompt_tokens)
        job = Job(
            input_ids = ids,
            max_new_tokens = max_new_tokens,
            min_new_tokens = max_new_tokens if ignore_eos else 0,       # the fork samples no end token before that
            seed = request["seed"],
            stop_conditions = [*loaded.eos, *filter(None, stop)],
            decode_special_tokens = True,
            filters = [] if grammar is None else [grammar],
            sampler = sampler,
            identifier = request["id"])
        self.enqueue(generator, request["id"],
                     Running(job, stop, prompt_tokens, penalties, grammar, request["model"], steps))

    def enqueue(self, generator, rid, running):
        self.generator = generator
        try:
            generator.enqueue(running.job)          # not through `step`: a bad request is no broken engine
        except BaseException:
            generator.cancel(running.job)           # it has no pages yet: removes it from the queue, if it got there
            raise
        self.running[rid] = running

    def report(self, e, rids):
        """The stack goes to golem's log: a reply carries only the message"""
        log(f"exl3: request {', '.join(map(str, rids))} failed\n{''.join(traceback.format_exception(e))}", sys.stderr)

    @staticmethod
    def classify(e):
        """`e`, or as `Broken` or `Lost` if later requests would meet it too"""
        if isinstance(e, (Broken, Lost, Refused)):
            return e
        if type(e).__name__ == "ExpertReadError" or "short read" in str(e):     # the latter from the n-gram table
            return Lost(f"{type(e).__name__}: {e}")
        if out_of_memory(e) or isinstance(e, OSError):                          # e.g. no room for Triton's kernel cache
            return e
        return Broken(f"{type(e).__name__}: {e}")

    @staticmethod
    def step(work):
        """Results of `work`, one call into the generator; what later requests would meet too becomes `Broken`"""
        try:
            results = work() or []
            for result in results:
                if result["stage"] == "error":
                    raise result["error"]
            return results
        except Exception as e:
            known = Engine.classify(e)
            if known is e:
                raise
            raise known from e

    def abandon(self, e, emit):
        """Ends every request: after a failure that names no job, or one that every request would meet"""
        self.report(e, self.running)
        e = self.classify(e)
        if not isinstance(e, Broken):               # a dead card may not answer
            pages = self.generator.pagetable
            try:
                self.generator.clear_queue()
            except Exception as cleanup:
                self.report(cleanup, self.running)
                if not out_of_memory(cleanup):
                    e = Broken(f"{type(cleanup).__name__}: {cleanup}")
            finally:                                # a page the failed prompt half overwrote would look valid
                self.generator.active_jobs.clear()
                self.generator.pending_jobs.clear()
                age = pages.access_serial
                pages.reset_page_table()
                pages.access_serial = pages.last_defrag_serial = age    # saved pages in RAM keep their order
        rids, self.running = list(self.running), {}
        error = failure(e)
        for rid in rids:
            emit(**error, id = rid)

    def tiers(self, model):
        """For `done`. `None` if they cannot be read: that must not cost the request its answer"""
        import torch
        from exllamav3.modules.expert_stream import STAGING_SLOTS, current_stream
        try:
            return self.read_tiers(torch, STAGING_SLOTS, current_stream(self.models[model].model.config))
        except Exception as e:
            log(f"exl3: no metrics: {type(e).__name__}: {e}", sys.stderr)

    @staticmethod
    def read_tiers(torch, staging, stream):
        free, total = torch.cuda.mem_get_info(0)
        if stream is not None:
            stream.count_reads()
        return dict(
            vram_free = free, vram_total = total,
            ram_fill = None if stream is None else len(stream.ram_of) / (stream.num_ram - staging),
            experts = None if stream is None else
                dict({k: stream.stats[k] for k in ("needed", "vram_hits", "ram_hits", "disk_reads")},
                     read_bytes = list(stream.read_bytes)))

    def done(self, rid, how, tokens, index):
        running = self.running.pop(rid)
        extra = dict(tiers = self.tiers(running.model)) if running.model else {}
        if running.steps is not None:
            extra["steps"] = running.steps
        return dict(extra, event = "done", id = rid, finish = how, prompt_tokens = running.prompt_tokens,
                    completion_tokens = tokens, stop_index = index)

    def withdraw(self, rid, emit):
        """Takes one job out of the generator. Returns the error reply if that failed for this job alone; if every
        request had to end, `running` is empty afterwards"""
        job = self.running[rid].job
        try:
            self.step(lambda: self.generator.cancel(job))   # keeps a checkpoint, so a retry does not start over
        except (Broken, Lost) as e:
            self.abandon(e, emit)
        except Exception as e:
            left = self.generator.active_jobs + self.generator.pending_jobs
            if all(other is job for other in left):     # it may have failed in `defrag`, with K/V pages half moved
                return self.abandon(e, emit)
            self.report(e, [rid])
            self.generator.reap_failed_job(job, e, [])
            return failure(e)

    def cancel(self, rid, emit):
        if running := self.running.get(rid):
            tokens = max(0, running.job.new_tokens)
            error = self.withdraw(rid, emit)
            if error is not None:
                del self.running[rid]
                emit(**error, id = rid)
            elif rid in self.running:
                emit(**self.done(rid, "cancelled", tokens, None))

    def advance(self, emit):
        """One `iterate()` call. A failure that names no job ends every request"""
        for running in self.running.values():
            for step in running.penalties:          # generated tokens only, never the prompt
                step.sustain_range = min(PENALTY_TOKENS, max(0, running.job.new_tokens))
        try:
            results = self.generator.iterate()
        except Exception as e:
            return self.abandon(e, emit)
        sent = set()
        for result in results:
            rid = result["job"].identifier          # an error result has no `identifier` of its own
            if rid not in self.running:
                continue
            if result["stage"] == "error":
                e = self.classify(result["error"])
                if isinstance(e, (Broken, Lost)):
                    return self.abandon(result["error"], emit)
                self.report(e, [rid])
                del self.running[rid]
                emit(**failure(e), id = rid)
                continue
            grammar = self.running[rid].grammar
            if grammar is not None and grammar.failed:
                continue                            # refused below, also when the job has just ended
            if result.get("text"):
                emit(event = "text", id = rid, text = result["text"])
                sent.add(rid)
            if result["eos"]:
                emit(**self.done(rid, *finish(result, self.running[rid].stop)))
        for rid, running in list(self.running.items()):
            if running.grammar is not None and running.grammar.failed:
                self.withdraw(rid, emit)
                if self.running.pop(rid, None) is None:
                    return                          # every request has ended
                emit(**failure(Refused(running.grammar.failed)), id = rid)
            elif rid not in sent:
                emit(event = "progress", id = rid)


def serve(sock, engine):
    """Every `generate` gets exactly one final reply with its `id`, `load` and `unload` one each. Error replies go out
    after the cleanup; a fatal one goes out at once, and ends every request at golem's end"""
    lines, failed = Lines(sock), []

    def send(event):
        sock.sendall((json.dumps(event) + "\n").encode())

    def emit(**event):
        if event["event"] == "error" and event["kind"] != "fatal":
            failed.append(event)                    # sent by `settle`, outside `except`, which holds the traceback
        else:
            send(event)

    def settle():
        if not failed:
            return
        try:
            engine.recover()
        except Exception as e:
            log(traceback.format_exc(), sys.stderr)
            why = f"then the card failed: {type(e).__name__}: {e}"
            failed[:] = [{**event, **failure(Broken(f"{event['message']}; {why}"))} for event in failed]
        for event in [event for event in failed if event["kind"] == "memory"][:-1]:
            event["kind"] = "request"               # one step's shortages are one failure to golem
        for event in failed:
            send(event)
        failed.clear()

    def handle(message):
        op, reply = message.pop("op"), None
        rid = {"id": message["id"]} if "id" in message else {}
        try:
            if op == "load":
                reply = dict(event = "loaded", **engine.load(**message))
            elif op == "plan":
                reply = dict(event = "planned", **engine.plan(**message))
            elif op == "unload":
                engine.unload(**message)
                reply = dict(event = "unloaded")
            elif op == "generate":
                engine.start(message)
            elif op == "cancel":
                engine.cancel(message["id"], emit)
        except ConnectionError:
            raise
        except Overflow as e:
            reply = dict(event = "overflow", prompt_tokens = e.prompt_tokens, ctx = e.ctx, **rid)
        except Exception as e:
            log(traceback.format_exc(), sys.stderr)
            reply = dict(failure(e), **rid)
        if reply is not None:
            emit(**reply)

    try:
        emit(event = "ready")
        while True:
            if not engine.running or lines.poll():
                if (message := lines.next()) is None:
                    break
                handle(message)
            else:
                engine.advance(emit)
            settle()
    except ConnectionError:
        pass
    finally:
        with contextlib.suppress(OSError):          # golem sees the end even if the card never answers again
            sock.shutdown(socket.SHUT_RDWR)
        engine.close()


def main(fd):
    """`fd` stays golem's: it closes it when this interpreter is done, so a crash here is noticed"""
    sys.stdout = sys.stderr     # the fork prints, and golem's stdout is for its own output
    import exllamav3    # noqa: F401    a broken installation then stops golem at start, not at the first request
    with socket.socket(fileno = os.dup(fd)) as sock:
        serve(sock, Engine())
