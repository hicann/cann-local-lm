"""Bounded 3003 Decode event model. Interpret the event slice, never run the TU.

Loops are projected after macro expansion. Unknown tests fork (including
unknown values read from tensors); states are merged only on equality. The
DF2 loaders, HC burst and shared/expert prologues transfer *live* events,
so their bodies are interpreted at each call, not checked as closed roots.
"""

from __future__ import annotations

import ast
import itertools
import operator
import re
from functools import lru_cache

from dav_l300_strict import EDGE, EVENT, SourceEvents, check


# Static command domains of the 41-bank v4 and 5-layer hybrid packages.
# Values are projection dimensions (N/256, K/512), not byte strides.
W4 = ((1, 4), (2, 4), (8, 4), (32, 4), (48, 4), (8, 8), (970, 4))
W8 = ((1, 4), (3, 4), (8, 4), (32, 4), (40, 4), (48, 4))
DRAFT = ((1, 4), (2, 4), (8, 4), (24, 4), (8, 12), (8, 20))
HANDOFF = {
    "HcDownBurst",
    "PrefetchSharedGate",
    "RunSharedExpert_W8_G256_Batch",
    "StageExpertA",
    "LoadX_Dense_G256",
    "LoadActSiluQuant_Dense_G256",
    "LoadX_Paired_G128",
    "LoadActSiluQuant_Paired_G128",
}
TRANSFER = re.compile(r"\b(" + "|".join(sorted(HANDOFF)) + r")\b")
EXIT = re.compile(r"\b(return|break|continue|goto|throw)\b")
TYPE = r"(?:u?int(?:8|16|32|64)_t|int|bool|auto|event_t|size_t)"
DECL = re.compile(
    r"(?:static\s+)?(?:(?:constexpr|const)\s+)?" + TYPE + r"\s+(.+);", re.S
)
LOOP = re.compile(
    TYPE + r"\s+(\w+)\s*=\s*([^;]+);\s*(?:(!\w+)\s*&&\s*)?\1\s*<\s*([^;]+);\s*"
    r"(?:\+\+\s*\1|\1\s*\+\+|\1\s*\+=\s*([^;]+))"
)
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.floordiv,
    ast.Mod: operator.mod,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.Gt: operator.gt,
    ast.LtE: operator.le,
    ast.GtE: operator.ge,
}


def _expr(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return lambda env: node.value
    if isinstance(node, ast.Name):
        return lambda env: env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        f = _expr(node.operand)
        return lambda env: not f(env)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        index = _expr(node.slice)
        return lambda env: env[node.value.id, index(env)]
    if isinstance(node, ast.BoolOp):
        items = list(map(_expr, node.values))
        op = all if isinstance(node.op, ast.And) else any
        return lambda env: op(f(env) for f in items)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left, right, op = node.left, node.comparators[0], node.ops[0]
    elif isinstance(node, ast.BinOp):
        left, right, op = node.left, node.right, node.op
    else:
        raise ValueError
    a, b = _expr(left), _expr(right)
    fn = OPS[type(op)]
    if isinstance(op, (ast.LShift, ast.RShift)):

        def shift(env):
            n = b(env)
            check(0 <= n < 64, "event shift out of bounds")
            return fn(a(env), n)

        return shift
    return lambda env: fn(a(env), b(env))


@lru_cache(maxsize=8192)
def expression(text):
    # Only integer/boolean expressions in the event slice are interpreted.
    # Unknowns are not silently converted to zero or a chosen branch.
    s = re.sub(r"\bstatic_cast\s*<\s*" + TYPE + r"\s*>\s*(?=\()", "", text)
    s = re.sub(r"\b(0x[0-9a-f]+|\d+)[ul]+\b", r"\1", s, flags=re.I)
    s = re.sub(r"\bEVENT_ID([0-7])\b", r"\1", s)
    s = " ".join(s.split()).replace("&&", " and ").replace("||", " or ")
    s = re.sub("!(?!=)", " not ", s).strip()
    if "?" in s and s.count("?") == 1 and s.count(":") == 1:
        cond, arms = s.split("?")
        a, b = arms.split(":")
        s = f"({a} if {cond} else {b})"
    try:
        expr = ast.parse(s, mode="eval").body
        if isinstance(expr, ast.IfExp):
            test, yes, no = map(_expr, (expr.test, expr.body, expr.orelse))
            return lambda env: yes(env) if test(env) else no(env)
        return _expr(expr)
    except (SyntaxError, ValueError, KeyError):
        return lambda env: None


def value(s, env):
    try:
        return expression(s)(env)
    except KeyError:
        return None


def domains(name):
    dims = {}
    shapes = ((None, None),)
    if name.startswith("Gemm"):
        shapes = DRAFT
        dims["kFp32Acc"] = (0, 1)
    elif name == "GemvW8_G256_Batch":
        shapes = W8
        dims["mode_out"] = (0, 1, 2)
    elif name in (
        "GemvSymW4_B128",
        "GemvSymW4_B128_Batch_Sub4",
        "GemvSymW4_B128_Batch_Dual8",
        "GemvSymW4_B128_Batch_Dual8_Fast",
    ):
        shapes = W4
    elif name == "GemvSymW4_B128_Fused8Exp_GUDown":
        dims["nExp"] = (8, 9)
    elif name == "GemvSymW4_B128_BatchUnique_GUDown":
        dims["N_TOT_EXP"] = range(66)
    elif name == "CubeGqaAttn":
        dims.update(B=range(1, 9), nKvChunks=range(1, 21))
    elif name == "RunQsaFlashCubeFp16":
        dims.update(nChunks=range(1, 146))
    elif name in ("RunQsa", "RunQsa_Batch"):
        dims["nChunks"] = range(1, 33)
    elif name == "RunSparseIndexer_Prepare":
        dims["nIdxCh"] = range(1, 19)
    elif name == "RunGdnRollback":
        dims.update(full=(0, 1))
    elif name == "RunMoe_Batch":
        dims.update(mipBEarly=(0, 128), S=range(1, 9))
    elif name in ("HcMix_W8_G256_Batch", "HcMix_W8_G256_Fused"):
        dims.update(combine_blk=(0, 0xFFFFFFFF), has_inj=(0, 1))
    if name in (
        "HcMix_W8_G256_Batch",
        "HcCombine_Batch",
        "RunGdn_Batch",
        "RunBaCubeFp16",
        "RunBaCubeFp16_FastFromL1",
    ):
        dims["S"] = range(1, 9)
    if name == "GemvSymW4_B128_Batch_Dual8_Fast":
        dims.update(S=range(5, 9), mode_out=(0, 3))
    if name == "VecNormRope128InPlace":
        dims["nHeads"] = (2, 16)
    for n, k in shapes:
        for args in itertools.product(*dims.values()):
            env = dict(zip(dims, args))
            if n is not None:
                env.update(n_tiles=n, k_spans=k)
            yield env


def distinct(states):
    if len(states) <= 1:
        return states
    unique = {}
    for e, live in states:
        key = frozenset(e.items()), frozenset(live)
        unique[key] = (e, live)
    check(len(unique) <= 256, "unbounded Decode event paths")
    return list(unique.values())


class DecodeEvents(SourceEvents):
    def __init__(self, src):
        super().__init__(src)
        self.functions = {}
        self.seen = set()
        self.budget = 160000000
        self.constants = {"true": 1, "false": 0, "nullptr": 0}
        offsets = {m.start(): i for i, m in enumerate(self.tokens)}
        for key, expr in re.findall(
            r"\bstatic constexpr uint32_t (\w+)\s*=\s*([^;]+);", self.src
        ):
            n = value(expr, self.constants)
            if n is not None:
                self.constants[key] = n
        covered = 0
        for m in re.finditer(
            r"__aicore__\s+(?:inline|__attribute__\(\(noinline\)\))?\s*\w+\s+(\w+)\s*\([^{};]*\)\s*(?:const\s*)?\{",
            self.src,
        ):
            i = offsets[m.end() - 1]
            j = self.end[i]
            text = self.text(i + 1, j)
            n = len(EVENT.findall(text))
            if not n and not TRANSFER.search(text):
                continue
            check(m[1] not in self.functions, "overloaded event function")
            covered += n
            self.functions[m[1]] = (i + 1, j)
        check(
            covered and covered == len(EVENT.findall(self.src)),
            "event outside audited Decode functions",
        )
        self.programs = {}
        self.active = set()
        self.boundaries = set()
        self.rings = {}
        for name, (a, b) in self.functions.items():
            self.needed = set()
            self.unsupported = set()
            tree = self.parse(a, b)
            while True:
                before = len(self.needed)
                program = self.slice(tree)
                if len(self.needed) == before:
                    break
            unexpected = self.unsupported & self.needed
            check(
                not unexpected,
                "unmodelled event mutation in " + name + ": " + str(sorted(unexpected)),
            )
            self.programs[name] = program
            body = self.text(a, b)
            if re.search(r"\bpreN\b", body):
                self.boundaries.add(name)
                check("preN" in self.needed, "unused prefetch bound")
                check(
                    not re.search(
                        r"(?:\+\+|--|(?<!&)&\s*)\bpreN\b|\bpreN\s*(?:\+\+|--|[-+*/%&|^<>]+=)",
                        body,
                    ),
                    "mutated prefetch bound",
                )
                expected = 0 if name in HANDOFF else 1
                check(
                    len(re.findall(r"\bpreN\s*=(?!=)", body)) == expected,
                    "reassigned prefetch bound",
                )
            if "stepCnt" in self.needed:
                stripped = re.sub(
                    r"\+\+stepCnt;|stepCnt\s*=\s*0u,|(?:\(stepCnt - 1u\)|stepCnt) & 1u",
                    "",
                    body,
                )
                check(
                    not re.search(r"\bstepCnt\b", stripped),
                    "unproved expert parity use",
                )

    def parse(self, i, end):
        result = []
        while i < end:
            j = self.statement(i)
            check(j <= end, "event statement outside scope")
            word = self.t[i]
            line = self.text(i, j)
            if (
                line.endswith("}")
                and j < end
                and self.t[j] == ";"
                and re.match(TYPE + r"\s+", line)
            ):
                j += 1
                line = self.text(i, j)
            if word == "{":
                result.append(("block", "", self.parse(i + 1, j - 1), []))
            elif word in ("for", "if", "do", "while", "switch"):
                if word == "do":
                    tail = self.statement(i + 1)
                    check(
                        self.text(tail + 2, j - 2).strip() == "0", "unexpected do loop"
                    )
                    result.append(("block", "", self.parse(i + 1, tail), []))
                else:
                    cond = i + 1 + (self.t[i + 1] == "constexpr")
                    body = self.end[cond] + 1
                    head = self.text(cond + 1, body - 1).strip()
                    check(
                        not EVENT.search(head) and not TRANSFER.search(head),
                        "event in condition",
                    )
                    tail = self.statement(body)
                    result.append(
                        (
                            word,
                            head,
                            self.parse(body, tail),
                            self.parse(tail + 1, j) if tail < j else [],
                        )
                    )
            elif EVENT.search(line):
                typed = re.fullmatch(
                    r"(Set|Wait)Flag<HardEvent::(\w+)>\((.*)\);", line, re.S
                )
                raw = re.fullmatch(
                    r"(set|wait)_flag\(PIPE_(\w+),\s*PIPE_(\w+),\s*(.*)\);", line, re.S
                )
                check(typed or raw, "unresolved Decode event " + line[:90])
                action, edge, slot = (
                    typed.groups() if typed else (raw[1], raw[2] + "_" + raw[3], raw[4])
                )
                check(
                    re.fullmatch(EDGE + "_" + EDGE, edge)
                    and edge.split("_")[0] != edge.split("_")[1],
                    "invalid Decode pipe pair",
                )
                result.append(("event", slot, action.lower() == "set", edge))
            elif TRANSFER.search(line):
                call = re.fullmatch(r"(\w+)(?:<(\w+)>)?\((.*)\);", line, re.S)
                check(call and call[1] in HANDOFF, "unproved event transfer")
                result.append(("call", call[3], call[1], call[2]))
            elif EXIT.search(line):
                check(word in ("break", "continue", "return"), "unresolved Decode exit")
                result.append((word, "", None, None))
            else:
                # Do not let an unsupported update retain a stale slot,
                # loop bound or guard. Loop headers have a separate parser.
                update = re.fullmatch(r"(\w+)\s*([+&])=\s*([^;]+);", line)
                if update and update[1] in ("nAcc", "lastChRows"):
                    result.append(
                        (
                            "assign",
                            update[1] + update[2] + "(" + update[3] + ")",
                            update[1],
                            None,
                        )
                    )
                    i = j
                    continue
                self.unsupported.update(
                    re.findall(
                        r"\b(\w+)\s*(?:\[[^]]+\]\s*)?(?:--|(?:<<|>>|[-+*/%&^|])=)", line
                    )
                )
                if not re.fullmatch(
                    r"const KvChunkDesc& _ck = kvChunks\[[^;]+\];", line
                ):
                    self.unsupported.update(
                        re.findall(r"(?:--|(?<!&)&(?!&))\s*\b(\w+)\b", line)
                    )
                decl = DECL.fullmatch(line)
                if decl and re.search(r"\b(mte3Pend(?:ing)?)\[2\]", line):
                    arr = re.fullmatch(
                        r"bool\s+(\w+)\[2\]\s*=\s*\{\s*false,\s*false\s*\};", line
                    )
                    check(arr, "unproved pending event bits")
                    result.extend(
                        [("assign", "false", arr[1], str(n)) for n in range(2)]
                    )
                elif decl or re.match(
                    r"^(?:\+\+\w+;|\w+\s*(?:\[[^]]+\])?\s*(?:\+\+|=(?!=)))", line
                ):
                    for part in decl[1].split(",") if decl else [line[:-1]]:
                        part = part.strip()
                        inc = re.fullmatch(r"(?:\+\+(\w+)|(\w+)\+\+)", part)
                        if inc:
                            key = inc[1] or inc[2]
                            result.append(("assign", key + "+1", key, None))
                        else:
                            v = re.fullmatch(
                                r"(\w+)(?:\[([^]]+)\])?\s*=\s*(.*)", part, re.S
                            )
                            if v and (not v[2] or v[1] in ("mte3Pend", "mte3Pending")):
                                result.append(("assign", v[3], v[1], v[2]))
            i = j
        return result

    def slice(self, tree):
        out = []
        for kind, text, a, b in tree:
            if kind in ("block", "if", "for", "while", "switch"):
                a, b = self.slice(a), self.slice(b)
                if not a and not b:
                    continue
                check(
                    kind in ("block", "if", "for"),
                    "unsupported Decode event control " + kind,
                )
            if kind == "assign" and a not in self.needed:
                continue
            self.needed.update(re.findall(r"\b[a-zA-Z_]\w*\b", text))
            if kind == "assign" and b:
                self.needed.update(re.findall(r"\b\w+\b", b))
            out.append((kind, text, a, b))
        return out

    def invoke(self, name, args, template, env, live):
        params = [p.strip() for p in args.split(",")]
        if name == "HcDownBurst":
            child = dict(bi=value(params[1], env), DEFER_SCALE=value(template, env))
        elif name.startswith("Load"):
            child = dict(
                k_spans=value(params[3 if name.startswith("LoadAct") else 2], env),
                preN=value(params[-1 if "Paired" in name else -2], env),
            )
        elif name == "RunSharedExpert_W8_G256_Batch":
            child = dict(prefetched=value(params[7], env) if len(params) == 8 else 0)
        else:
            child = {}
        check(None not in child.values(), "unresolved handoff arguments: " + name)
        states = self.function(name, child, live)
        return [(env.copy(), events) for _, events in states]

    def step(self, instruction, env, live):
        kind, text, a, b = instruction
        if kind == "event":
            slot = value(text, env)
            check(
                slot is not None and 0 <= slot < 8 and b not in ("V_S", "M_MTE1"),
                f"unknown or illegal Decode event {b}({text})",
            )
            key = (b, str(slot))
            self.used.add(key)
            if a:
                check(key not in live, f"live Decode event overwritten {key} ({text})")
                live.add(key)
            else:
                check(key in live, f"unmatched Decode wait {key} ({text})")
                live.remove(key)
        elif kind == "assign":
            key = a
            if b is not None:
                idx = value(b, env)
                check(idx in (0, 1), "unproved event pending bit " + a + "[" + b + "]")
                key = a, idx
            if a in ("nGrps", "nxtNGrpsGu", "nxtNGrpsDn") and re.fullmatch(
                r"\((?:nAct|nxtNActGu|nxtNActDn) \+ 3u\) >> 2u", text
            ):
                # Every selected expert has 1..8 active rows. Fork again
                # for *each* new mask, not just once per expert loop.
                return [({**env, a: n}, live.copy()) for n in (1, 2)]
            val = value(text, env)
            if val is None:
                if a in self.inputs:
                    check(
                        a in ("nIdxCh", "nChunks", "N_TOT_EXP", "mipBEarly", "full"),
                        "overwritten Decode input " + a,
                    )
                    val = self.inputs[a]
                elif a in (
                    "defer",
                    "deferConv",
                    "deferred",
                    "commitConv",
                    "_fromL1",
                    "reuseExpertRows",
                    "prefetchGate",
                    "direct",
                ):
                    return [({**env, a: n}, live.copy()) for n in (0, 1)]
                else:
                    check(
                        key
                        not in ("preN", "RING_N", "total_chunks", "k_spans", "n_tiles"),
                        "unresolved Decode ring variable " + str(key),
                    )
                    env.pop(key, None)
                    return [(env, live)]
            if key == "preN":
                ring = env.get("RING_N")
                total = env.get("total_chunks")
                check(
                    ring
                    and 2 <= ring <= 8
                    and total
                    and 0 < total <= 4096
                    and val == min(total, ring - 1),
                    "unproved prefetch bound",
                )
                self.rings.setdefault(ring, set()).add(val)
            if key == "stepCnt":
                # Quotient by parity: the only two projections are
                # current (stepCnt & 1) and prior ((stepCnt - 1) & 1).
                val &= 1
            env[key] = val
        elif kind == "block":
            return self.execute(a, [(env, live)])
        elif kind == "call":
            return self.invoke(a, text, b, env, live)
        elif kind == "if":
            test = value(text, env)
            if test is None:
                left = self.execute(a, [(env.copy(), live.copy())])
                right = self.execute(b, [(env, live)])
                return distinct(left + right)
            return self.execute(a if test else b, [(env, live)])
        elif kind == "return":
            check(
                not live and not self.active.intersection(HANDOFF),
                "undrained Decode return " + str(live),
            )
            return []
        elif kind in ("break", "continue"):
            env["@exit"] = kind
        elif kind == "for":
            m = LOOP.fullmatch(text)
            check(m, "unsupported Decode loop " + text)
            iv, start, guard, stop, step = m.groups()
            if guard:
                check(value(guard, env) is not None, "unknown induction guard " + text)
                if not value(guard, env):
                    return [(env, live)]
            lo, hi, step = value(start, env), value(stop, env), value(step or "1", env)
            check(step and step > 0, "unknown Decode stride " + text)
            if lo is None or hi is None:
                check(
                    not re.search(r"\b(preN|RING_N|total_chunks|k_spans)\b", text),
                    "unproved prefetch loop",
                )

                # Quantify an arbitrary iteration only for identity back edges.
                # Quantify carried values as well as the induction variable;
                # a balanced first iteration is insufficient (toggle/counter).
                def forget(nodes):
                    for kind, _, lhs, rhs in nodes:
                        if kind == "assign":
                            env.pop(lhs, None)
                            if rhs is not None:
                                for k in (0, 1):
                                    env.pop((lhs, k), None)
                        if kind in ("if", "block", "for"):
                            forget(lhs)
                            forget(rhs)

                forget(a)
                env.pop(iv, None)
                for e, after in self.execute(a, [(env.copy(), live.copy())]):
                    check(
                        after == live and e.get("@exit") in (None, "continue"),
                        "unproved Decode back edge " + text,
                    )
                return [(env, live)]
            check(
                0 <= lo <= 65536
                and 0 <= hi <= 102400
                and len(range(lo, hi, step)) <= 4096,
                "Decode loop bound " + text,
            )
            states = [(env, live)]
            done = []
            trips = range(lo, hi, step)
            if text.startswith(("uint8_t ", "int8_t ")):
                limit = 255 if text.startswith("uint") else 127
                check(
                    lo <= limit and (not trips or trips[-1] + step <= limit),
                    "Decode induction overflow",
                )
            for n in trips:
                for e, _ in states:
                    e[iv] = n
                paths = self.execute(a, states)
                states = []
                for e, l in paths:
                    check(
                        e[iv] == n and value(stop, e) == hi,
                        "modified Decode bound " + text,
                    )
                    (done if e.pop("@exit", None) == "break" else states).append((e, l))
                states = distinct(states)
            return distinct(done + states)
        else:
            raise ValueError("unhandled Decode event statement")
        return [(env, live)]

    def execute(self, program, states):
        for ins in program:
            self.budget -= len(states)
            check(self.budget >= 0, "Decode event proof too large")
            result = []
            for env, live in states:
                if "@exit" in env:
                    result.append((env, live))
                else:
                    result.extend(self.step(ins, env, live))
            states = result
        return states

    def function(self, name, inputs, live):
        check(
            name not in self.active and name in self.functions,
            "unresolved or recursive event call " + name,
        )
        self.active.add(name)
        self.seen.add(name)
        old = self.inputs
        self.inputs = inputs
        try:
            states = self.execute(
                self.programs[name], [({**self.constants, **inputs}, live)]
            )
            check(all("@exit" not in e for e, _ in states), "invalid loop exit")
            return states
        except ValueError as exc:
            raise ValueError(f"{name} {inputs}: {exc}") from exc
        finally:
            self.active.remove(name)
            self.inputs = old

    def root(self, name):
        self.inputs = {}
        for inputs in domains(name):
            for _, live in self.function(name, inputs, set()):
                check(not live, f"undrained Decode event {name} {inputs}: {live}")

    def validate_shapes(self, draft):
        # Check the call sites as well as the callee loops. Never sample N/K
        # from a command or infer them from the size of one test input.
        if draft:
            roots = {"GemmW8_G256", "GemmAW4_G256", "GemmAW4_G128"}
            for name in roots:
                sites = re.findall(
                    r"\b" + name + r"(?:<\w+>)?\s*\(([^;{}]*)\)\s*;", self.src
                )
                check(sites, "unreachable draft projection")
                for args in sites:
                    check(
                        tuple(value(a.strip(), {}) for a in args.split(",")[1:3])
                        in DRAFT,
                        "unknown draft projection shape",
                    )
        else:
            roots = {
                "GemvW8_G256_Batch",
                "GemvSymW4_B128",
                "GemvSymW4_B128_Batch_Sub4",
                "GemvSymW4_B128_Batch_Dual8",
                "GemvSymW4_B128_Batch_Dual8_Fast",
            }
            for name in roots | {"GemvSymW4_B128_Batch", "GemvQuant"}:
                for args in re.findall(
                    r"\b" + name + r"\s*\(([^;{}]*)\)\s*;", self.src
                ):
                    dims = [a.strip() for a in args.split(",")]
                    if name == "GemvQuant":
                        n, k = dims[3:5]
                        n = 970 * 256 if n == "lmNT * 256u" else value(n, {})
                        k = value(k, {})
                        check(
                            n
                            and k
                            and (n // 256, k // 512) in W4
                            and not n % 256
                            and not k % 512,
                            "unknown quant projection shape",
                        )
                        continue
                    n, k = dims[2:4]
                    if n == "n_tiles" and k in ("k_spans", "K >> 9u"):
                        continue  # checked at GemvQuant and Batch callers above
                    n = 970 if n == "lmNT" else value(n, {})
                    check(
                        (n, value(k, {}))
                        in (W8 if name == "GemvW8_G256_Batch" else W4),
                        "unknown projection shape " + name,
                    )
        check(self.boundaries - HANDOFF == roots, "unexpected prefetch owners")

    def run(self):
        for name in sorted(self.functions.keys() - HANDOFF):
            self.root(name)
        check(
            self.used and self.seen == self.functions.keys(), "unreached event handoff"
        )
        return self.used
