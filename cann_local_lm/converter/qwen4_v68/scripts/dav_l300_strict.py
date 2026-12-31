"""Fail-closed audit of *linked* dav-l300 code. No best-effort ELF carving.

For KirinX90 ATC, derive the inventory from the IMOD partition table, EBUC
record, ELF section/symbol tables and BiSheng's byte-exact disassembly. Other
toolchains supply MODEL.omc.audit.json (schema 1): target, machine,
flags, source_sha256, omc_sha256, resources and segments. Segments cover every
byte in order: {kind: header|data|elf, offset, size, sha256}. ELF entries also
carry sections: {name: {entry_symbol: address}}, dma and events (ordered lists
of [section, address, ...]). Unknown encodings or remaining code relocations
require a new lowering proof; do not guess a stack effect from a mnemonic.
"""

from __future__ import annotations

import ast
import hashlib
import json
import operator
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

LIMITS = {"L1": 1040384, "UB": 131072, "L0A": 65536, "L0B": 65536, "L0C": 131072}
POSITIONS = {
    "A1": "L1",
    "B1": "L1",
    "C1": "L1",
    "A2": "L0A",
    "B2": "L0B",
    "CO1": "L0C",
    "VECCALC": "UB",
    "VECIN": "UB",
    "VECOUT": "UB",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


_LOCAL_INCLUDE_RE = re.compile(
    rb'^[ \t]*#[ \t]*include[ \t]+"([^"\r\n]+)"[ \t]*(?://[^\r\n]*)?(?:\r?\n)?$'
)


def expand_local_includes_bytes(
    cpp_path: Path,
    _active: frozenset[Path] | None = None,
    suffixes: tuple[str, ...] = (".inl",),
) -> bytes:
    """Recursively expand local quoted `#include "*.inl"` directives.

    Single-file kernels with no matching local `.inl` includes return their
    exact raw bytes unchanged so `source_sha256` remains byte-identical.
    """
    cpp_path = Path(cpp_path)
    resolved = cpp_path.resolve()
    active = frozenset() if _active is None else _active
    check(resolved not in active, f"cyclic local include: {cpp_path}")
    next_active = active | {resolved}
    raw = cpp_path.read_bytes()
    out: list[bytes] = []
    changed = False
    for line in raw.splitlines(keepends=True):
        m = _LOCAL_INCLUDE_RE.match(line)
        if m:
            rel = m.group(1).decode("utf-8", errors="replace")
            inc_path = (cpp_path.parent / rel).resolve()
            if inc_path.suffix in suffixes and inc_path.is_file():
                body = expand_local_includes_bytes(inc_path, next_active, suffixes)
                if body and not body.endswith(b"\n") and line.endswith(b"\n"):
                    body += b"\n"
                out.append(body)
                changed = True
                continue
        out.append(line)
    return b"".join(out) if changed else raw


def expand_local_includes(cpp_path: Path) -> str:
    """Return UTF-8 text of `cpp_path` with local `.inl` includes expanded."""
    return expand_local_includes_bytes(cpp_path).decode("utf-8", errors="replace")


def number(text, names):
    """Closed integer grammar; never evaluate input as Python or shell code."""
    text = re.sub(r"\b(0x[\da-f]+|\d+)[ul]+\b", r"\1", text.strip(), flags=re.I)
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.floordiv,
        ast.LShift: operator.lshift,
        ast.RShift: operator.rshift,
        ast.BitOr: operator.or_,
    }

    def visit(n):
        if isinstance(n, ast.Constant) and type(n.value) is int:
            return n.value
        if isinstance(n, ast.Name) and n.id in names:
            return names[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            x, y = visit(n.left), visit(n.right)
            check(
                0 <= x < 2**64
                and 0 <= y < 2**64
                and (not isinstance(n.op, (ast.LShift, ast.RShift)) or y < 64),
                "invalid constant operands",
            )
            return ops[type(n.op)](x, y)
        raise ValueError("unresolved size: " + text)

    try:
        value = visit(ast.parse(text, mode="eval").body)
    except SyntaxError as exc:
        raise ValueError("unresolved expression: " + text) from exc
    check(0 <= value < 2**64, "size overflow")
    return value


def calls(src, name):
    for match in re.finditer(r"\b(?:" + name + r")\s*\(", src):
        depth = 0
        args = []
        start = match.end()
        for i in range(start, len(src)):
            c = src[i]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                if not depth:
                    args.append(src[start:i].strip())
                    break
                depth -= 1
            elif c == "," and not depth:
                args.append(src[start:i].strip())
                start = i + 1
        else:
            raise ValueError("unterminated " + name)
        yield args


def vec_blocks(src):
    for start in re.finditer(r"\b(?:__VEC_SCOPE__|__simd_vf__)\b[^;{]*\{", src):
        level = 1
        for i in range(start.end(), len(src)):
            level += (src[i] == "{") - (src[i] == "}")
            if not level:
                yield src[start.end() : i]
                break
        else:
            raise ValueError("incomplete vector scope")


def source_audit(src):
    if isinstance(src, Path):
        src = expand_local_includes(src)
    check(src.strip(), "empty kernel source")
    trap = re.search(
        r"\b(?:M_MTE1|ASCEND_IS_AI[CV]|MulDstAdd|load_cbuf_to_cb_transpose|copy_ubuf_to_ubuf)\b|"
        r"\bPIPE_M\s*,\s*PIPE_MTE1\b|MaskMergeMode\s*::\s*MERGING|ifTranspose\s*=\s*(?:true|1)|"
        r"\b(?:PIPE_V\s*,\s*PIPE_S|HardEvent\s*::\s*V_S)\b",
        src,
    )
    check(not trap, "dav-l300 erratum " + str(trap and trap[0]))
    for body in vec_blocks(src):
        check(
            not re.search(r"\b\w+(?:\s*<[^;]+?>)?\s+\w+\s*\[", body),
            "scalar stack array in vector scope",
        )
        check(
            not re.search(
                r"\b(?:for|while)\s*\(",
                re.sub(r"#\s*pragma\s+nounroll\s*for\s*\(", "(", body),
            ),
            "VF loop without nounroll",
        )
        captures = set(re.findall(r"\b(\w+)\s*\.\s*GetPhyAddr\s*\(", body))
        check(len(captures) <= 5, "too many VF base captures")
    consts = {}
    for name, expr in re.findall(
        r"\b(?:constexpr|const)\s+\w+\s+(\w+)\s*=\s*([^;]+);", src
    ):
        try:
            val = number(expr, consts)
        except (ValueError, ArithmeticError):
            continue
        check(name not in consts or consts[name] == val, "ambiguous constant " + name)
        consts[name] = val
    locations = {}
    for pos, names in re.findall(
        r"\bT(?:Buf|Que)\s*<\s*(?:\w+::)*(\w+)[^>]*>\s*([^;]+);", src
    ):
        for key in names.split(","):
            locations[key.strip()] = POSITIONS.get(pos)
    resources = dict.fromkeys(LIMITS, 0)
    for args in calls(src, "InitBuffer"):
        check(len(args) in (2, 3), "unknown InitBuffer overload")
        name = args[0]
        space = locations.get(name)
        if name not in locations:
            space = next(
                (k for k in LIMITS if re.search(k + r"(?:Buf)?\d*$", name, re.I)), None
            )
        check(space in LIMITS, "unknown InitBuffer placement: " + name)
        size = number(args[-1], consts)
        slots = number(args[1], consts) if len(args) == 3 else 1
        check(size and slots, "empty InitBuffer")
        resources[space] += slots * ((size + 31) & ~31)
        check(
            resources[space] <= LIMITS[space],
            space + " allocation exceeds " + str(LIMITS[space]),
        )
    direct = list(
        re.finditer(
            r"\bLocalTensor\s*<\s*uint8_t\s*>\s+\w+\s*\(\s*TPosition::(\w+)\s*,"
            r"\s*([^,]+),\s*([^;)]+)\)\s*;",
            src,
        )
    )
    check(
        len(direct)
        == len(re.findall(r"\bLocalTensor\s*<[^>]+>\s*\w*\s*[({]\s*TPosition::", src)),
        "unproved direct allocation",
    )
    for match in direct:
        space = POSITIONS.get(match[1])
        check(
            space and not resources[space] and number(match[2], consts) == 0,
            "overlapping direct allocation",
        )
        size = number(match[3], consts)
        check(0 < size <= LIMITS[space] and size % 32 == 0, "invalid direct allocation")
        resources[space] = size
    local = set(
        re.findall(r"(?:LocalTensor\s*<[^>]+>|__ubuf__\s+\w+\s*\*)\s*(\w+)", src)
    )
    for name, base in re.findall(r"\bauto\s*[*&]?\s*(\w+)\s*=\s*(\w+)", src):
        if base in local:
            local.add(name)
    for args in calls(src, "DataCopy"):

        def ub(arg):
            return any(
                x in local or "ub" in x.lower() for x in re.findall(r"\b\w+\b", arg)
            )

        check(
            len(args) >= 3 and not (ub(args[0]) and ub(args[1])),
            "UB->UB DataCopy or unknown arguments",
        )
    for args in calls(src, "copy_gm_to_cbuf_align"):
        check(len(args) >= 4, "unknown aligned DMA")
        n = number(args[4] if len(args) > 4 else args[-1], consts)
        check(n and n % 32768, "aligned-copy trap")
    # Disassembly also verifies the actual producer/consumer path. Count all
    # spellings here so a source pre-set cannot silently disappear at link time.
    flags = {}
    for m in re.finditer(
        r"\b(SetFlag|WaitFlag)\s*<\s*(?:\w+::)*(\w+)\s*>\s*\(([^)]*)\)|"
        r"\b(set_flag|wait_flag)\s*\(([^,]+),([^,]+),([^)]*)\)",
        src,
    ):
        name = m[1] or m[4]
        edge = m[2] or "_".join(x.strip().replace("PIPE_", "") for x in (m[5], m[6]))
        slot = (m[3] or m[7]).strip()
        key = edge, slot
        flags[key] = flags.get(key, 0) + (1 if name.lower().startswith("set") else -1)
    check(not any(flags.values()), "undrained source event")
    if re.search(r"\bcopy_matrix_cc_to_ub\s*\(", src):
        check(
            any(edge == "M_FIX" for edge, _ in flags)
            and any(edge == "FIX_V" for edge, _ in flags)
            and any(
                edge == "V_MTE1" and slot in ("7", "7u", "EVENT_ID7")
                for edge, slot in flags
            ),
            "missing M->FIX->V->MTE1(7) ownership chain",
        )
    if any(edge == "FIX_MTE1" for edge, _ in flags):
        check(
            "copy_cbuf_to_fbuf" in src and any(edge == "MTE1_FIX" for edge, _ in flags),
            "bare FIX_MTE1 without FB0 handshake",
        )
    return resources


def bounded(blob, offset, size):
    check(
        0 <= offset <= len(blob) and 0 <= size <= len(blob) - offset,
        "out of bounds ELF/segment",
    )
    return blob[offset : offset + size]


HIIPU = 0x1029
L300_FLAGS = 0x960000


def string_at(table, offset):
    check(
        0 <= offset < len(table) and table.find(b"\0", offset) >= 0,
        "invalid ELF string",
    )
    return table[offset : table.index(b"\0", offset)].decode("ascii")


def hiipu_symbols(blob, rows, labels):
    """Read functions from STT_FUNC, not from potentially incomplete dump labels."""
    check(
        len(set(labels)) == len(labels) and labels.count(".text") == 1,
        "duplicate/missing HiIPU section",
    )
    text = labels.index(".text")
    check(
        rows[text][2:4] == (6, 0) and sum(bool(r[2] & 4) for r in rows) == 1,
        "unexpected HiIPU code layout",
    )
    sym = labels.index(".symtab")

    def data(i):
        return bounded(blob, *rows[i][4:6])

    check(
        rows[sym][1] == 2
        and rows[sym][9] == 24
        and rows[sym][5] % 24 == 0
        and rows[sym][6] == labels.index(".strtab")
        and rows[rows[sym][6]][1] == 3,
        "bad HiIPU symbol table",
    )
    strings = data(rows[sym][6])
    symbols = [
        (string_at(strings, n), t, idx, value, size)
        for n, t, _, idx, value, size in struct.iter_unpack("<IBBHQQ", data(sym))
    ]
    functions = {}
    cursor = 0
    for name, t, idx, pc, size in sorted(symbols, key=lambda x: x[3]):
        if t & 15 != 2:
            continue
        check(
            idx == text
            and pc == cursor
            and size > 0
            and not size % 4
            and name
            and name not in functions,
            "undefined, overlapping or discontinuous HiIPU function",
        )
        functions[name] = pc
        cursor += size
    check(cursor == rows[text][5] and functions, "incomplete HiIPU symbol coverage")
    reloc = {}
    for i, row in enumerate(rows):
        if row[1] not in (4, 9) and not labels[i].startswith((".rel.", ".rela.")):
            continue
        check(
            row[1] == 4
            and row[6] == sym
            and row[9] == 24
            and row[5] % 24 == 0
            and labels[i] in (".rela.text", ".rela.debug_frame")
            and 0 < row[7] < len(rows)
            and labels[row[7]] == labels[i][5:],
            "unknown HiIPU relocation section",
        )
        if row[7] != text:
            continue
        for pc, info, addend in struct.iter_unpack("<QQq", data(i)):
            check(0 < info >> 32 < len(symbols), "unresolved HiIPU relocation")
            name, t, idx, value, size = symbols[info >> 32]
            check(
                name in ("g_sysWorkspaceReserved", "g_tPipePtr")
                and info & 0xFFFFFFFF == 0x123
                and t == 0x21
                and size == 8
                and idx < len(rows)
                and labels[idx] == ".bl_uninit"
                and rows[idx][1] == 8
                and value + size <= rows[idx][5]
                and not addend
                and pc % 4 == 0
                and pc < cursor
                and pc not in reloc,
                "illegal .rela.text relocation: " + name,
            )
            reloc[pc] = name
    return functions, reloc


def sections(blob, machine, flags, details=None):
    check(len(blob) > 256, "tiny/dead ELF <= 256 B")
    (
        ident,
        kind,
        arch,
        ver,
        entry,
        ph,
        sh,
        ef,
        ehsize,
        phsize,
        phnum,
        shsize,
        count,
        strings,
    ) = struct.unpack_from("<16sHHIQQQIHHHHHH", blob)
    check(
        ident[:7] == b"\x7fELF\x02\x01\x01"
        and ver == 1
        and kind in (1, 2, 3)
        and ehsize == 64,
        "not target ELF64 LE",
    )
    # e_machine and e_flags are pinned by the target linker inventory; never
    # infer a target from ELF class alone or accept common host architectures.
    check(
        arch == machine
        and arch not in (0, 3, 8, 20, 21, 40, 62, 183, 243)
        and ef == flags,
        "wrong architecture or target flags",
    )
    if arch == HIIPU:
        check(
            ef == L300_FLAGS and kind == 2 and not entry,
            "wrong HiIPU flags or linked image type",
        )
    check(0 < strings < count < 4096 and shsize == 64 and sh >= 64, "bad section table")
    table = bounded(blob, sh, count * 64)
    rows = list(struct.iter_unpack("<IIQQQQIIQQ", table))
    strtab = rows[strings]
    check(strtab[1] == 3, "bad section name table")
    names = bounded(blob, strtab[4], strtab[5])
    code = {}
    labels = []
    intervals = [(0, 64), (sh, sh + len(table))]
    if phnum:
        check(phsize == 56 and phnum < 256, "bad program table")
        intervals.append((ph, ph + phnum * phsize))
    for i, (
        name,
        typ,
        attr,
        addr,
        off,
        size,
        link,
        info,
        alignment,
        entsize,
    ) in enumerate(rows):
        check(
            name < len(names) and names.find(b"\0", name) >= 0, "malformed section name"
        )
        label = string_at(names, name)
        labels.append(label)
        if typ != 8 and size:
            bounded(blob, off, size)
            intervals.append((off, off + size))
        check(not attr & 0x800, "compressed section")
        if arch != HIIPU and typ in (4, 9) and size:
            check(
                0 < info < count and not rows[info][2] & 4,
                "unresolved executable relocation",
            )
        if attr & 4 or label.startswith((".text", ".vector.thread")):
            check(
                typ == 1
                and attr & 4
                and size
                and size % 4 == 0
                and not addr % 4
                and label
                and label not in code,
                "dead, duplicate or unreadable code section",
            )
            code[label] = (addr, bounded(blob, off, size))
    intervals.sort()
    check(
        all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])),
        "overlapping ELF sections",
    )
    check(
        not any(blob[intervals[-1][1] :])
        and all(not any(blob[a[1] : b[0]]) for a, b in zip(intervals, intervals[1:])),
        "unaccounted ELF payload",
    )
    check(
        code and any(label.startswith(".text") for label in code),
        "missing executable text",
    )
    if phnum:
        for typ, attr, off, va, pa, n, mem, align in struct.iter_unpack(
            "<IIQQQQQQ", bounded(blob, ph, 56 * phnum)
        ):
            bounded(blob, off, n)
            if typ == 1 and attr & 1:
                check(
                    n == mem
                    and n
                    == sum(
                        r[5]
                        for r in rows
                        if r[2] & 4 and off <= r[4] and r[4] + r[5] <= off + n
                    ),
                    "executable bytes outside inventoried sections",
                )
    if arch == HIIPU:
        functions, reloc = hiipu_symbols(blob, rows, labels)
        if details is not None:
            details.update(functions=functions, relocations=reloc)
    if entry:
        check(
            any(a <= entry < a + len(data) for a, data in code.values()),
            "ELF entry outside code",
        )
    return code


# Deliberately finite vocabulary: new ISA spellings need review. In particular
# neither a disassembler banner nor a .word line constitutes target evidence.
PLAIN = set(
    "ADD ADDI SUB SUBI MOV MOVI MOVK MOVZ MUL AND OR ORR XOR EOR LSL LSR ASR CMP CMPI TST NOP "
    "LDR STR LDP STP LD ST LD_IO ST_IO DSB ISB RET BL CALL B BRANCH JMP BEQ BNE BLT BGT BLE BGE "
    "CBZ CBNZ TBZ TBNZ".split()
)
TARGET = set(
    "SET_FLAG SET_FLAGI WAIT_FLAG WAIT_FLAGI PIPE_BARRIER BAR SYNC MAD MMAD VF_CALL "
    "COPY_MATRIX_CC_TO_UB COPY_GM_TO_CBUF COPY_GM_TO_UBUF COPY_UBUF_TO_GM COPY_CBUF_TO_FBUF "
    "LOAD_3D LOAD_2D VADD VMUL VSUB VMAX VMIN VEXP VCAST VLD VST VBR VRET".split()
)
CALLS = {"BL", "CALL", "VF_CALL"}
RETURNS = {"RET", "VRET"}
BRANCHES = {
    "B",
    "BRANCH",
    "JMP",
    "BEQ",
    "BNE",
    "BLT",
    "BGT",
    "BLE",
    "BGE",
    "CBZ",
    "CBNZ",
    "TBZ",
    "TBNZ",
}
IMM = r"[-+]?(?:0X[0-9A-F]+|[0-9]+)"


def disassemble(text, code, expected):
    check(text.strip(), "empty target disassembly")
    check(set(code) == set(expected), "linker executable section inventory mismatch")
    section = None
    entries = {s: {} for s in code}
    insns = {}
    cursor = {s: addr for s, (addr, _) in code.items()}
    recognized = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if "file format" in line:
            check(
                re.search(r"elf64[-\w]*(?:cce|aicore|dav|ascend)", line, re.I),
                "not a target disassembler",
            )
            continue
        m = re.fullmatch(r"Disassembly of section (\S+):", line)
        if m:
            section = m[1]
            check(section in code, "unknown disassembled section " + section)
            continue
        check(section is not None, "unrecognized disassembler output")
        m = re.fullmatch(r"([\da-fA-F]+) <([^>]+)>:", line)
        if m:
            pc = int(m[1], 16)
            check(
                pc == cursor[section] and m[2] not in entries[section],
                "missing or duplicate symbol coverage",
            )
            entries[section][m[2]] = pc
            continue
        m = re.fullmatch(
            r"([0-9a-fA-F]+):\s+((?:[a-fA-F0-9]{2}\s+){4}|[0-9a-fA-F]{8}\s+)([\w.]+)(?:\s+(.*))?",
            line,
        )
        check(m, "unknown opcode, directive or partial disassembly: " + line[:100])
        pc = int(m[1], 16)
        addr, blob = code[section]
        check(pc == cursor[section], "gap in instruction coverage")
        raw_bytes = bytes.fromhex(m[2])
        if len(m[2].split()) == 1:
            raw_bytes = raw_bytes[::-1]
        check(
            blob[pc - addr : pc - addr + 4] == raw_bytes, "disassembly bytes mismatch"
        )
        cursor[section] += 4
        opcode = m[3].upper()
        op = opcode.split(".")[0]
        args = (m[4] or "").upper().strip()
        check(
            op not in ("PUSH_PB", "POP_PB", "DCCI", "BLR", "BR", "JALR"),
            "spill or unresolved indirect control transfer: " + op,
        )
        check(op in PLAIN or op in TARGET, "unrecognized target opcode " + op)
        if "." in opcode and not op.startswith(("SET_FLAG", "WAIT_FLAG")):
            suffix = opcode.split(".", 1)[1]
            if op == "MMAD":
                check(
                    suffix in ("F162F16", "S8", "S8S4"),
                    "unsupported dav-l300 MMAD " + opcode,
                )
            elif op == "B":
                check(
                    suffix
                    in ("NE", "EQ", "GT", "GE", "LT", "LE", "HI", "HS", "LS", "LO"),
                    "unknown conditional branch",
                )
            else:
                check(
                    op not in CALLS | RETURNS | BRANCHES
                    and re.fullmatch(r"[BSUF](?:8|16|32|64)", suffix),
                    "unknown target modifier " + opcode,
                )
        check(
            not re.search(
                r"(?:WAIT|SET)_FLAGI?[. ](?:PIPE_)?V[., ]+\s*(?:PIPE_)?S\b",
                opcode + " " + args,
            ),
            "WAIT_FLAGI.V.S or equivalent scalar event",
        )
        check(not re.search(r"M[., ]+\s*MTE1\b", opcode + " " + args), "M_MTE1")
        recognized |= op in TARGET
        insns[section, pc] = (op, opcode, args)
    check(recognized, "no recognized target instruction")
    check(
        all(cursor[s] == a + len(blob) for s, (a, blob) in code.items()),
        "incomplete instruction coverage",
    )
    check(
        entries == expected and all(entries.values()),
        "missing or extra linked entries/VFs",
    )
    return insns


def stack_delta(op, args, depth, fp):
    args = re.sub(r"\bXSP\b", "SP", args)
    if op == "MOV" and re.fullmatch(r"X29,\s*SP", args):
        return depth, depth
    if op == "MOV" and re.fullmatch(r"SP,\s*X29", args):
        check(fp is not None, "unknown X29 frame base")
        return fp, fp
    if op in ("ADD", "ADDI", "SUB", "SUBI") and re.match(r"SP\b", args):
        m = re.fullmatch(r"SP,\s*SP,\s*#?(" + IMM + r")(?:,\s*LSL\s*#?(12))?", args)
        check(m, "dynamic stack frame")
        delta = int(m[1], 0) * (4096 if m[2] else 1)
        depth += delta if op.startswith("SUB") else -delta
    elif op in ("STP", "LDP", "STR", "LDR", "ST", "LD") and re.search(
        r"\[\s*(?:SP|X29)\b", args
    ):
        m = re.search(
            r"\[\s*(SP|X29)(?:,\s*#?(" + IMM + r"))?\](!|,\s*#?(" + IMM + r"))?$", args
        )
        check(
            m and (m[1] == "SP" or (not m[3] and fp is not None)),
            "unknown indexed frame",
        )
        offset = int(m[2] or "0", 0)
        base = depth if m[1] == "SP" else fp
        size = (2 if op in ("STP", "LDP") else 1) * (4 if args.startswith("W") else 8)
        if m[3] == "!":
            depth -= offset
            base, offset = depth, 0
        check(size <= base - offset <= depth, "stack access outside live frame")
        if m[4]:
            depth -= int(m[4], 0)
        if op.startswith("L") and "X29" in args.split("[")[0]:
            fp = None
    else:
        check(
            not re.search(r"\b(?:SP|X29|X30|FP|LR)\b", args)
            or (op == "RET" and args == "X30"),
            "unknown SP/frame/link-register effect",
        )
    check(depth >= 0 and depth % 8 == 0, "negative or misaligned stack depth")
    return depth, fp


def target(section, args, entries, insns):
    m = re.search(r"(?:^|,\s*)(?:0X)?([0-9A-F]+)(?:\s+<([^>]+)>)?$", args)
    check(m, "unresolved/indirect call or branch")
    pc = int(m[1], 16)
    if m[2] and "+" not in m[2]:
        hits = [
            s
            for s, v in entries.items()
            for name, addr in v.items()
            if name.upper() == m[2] and addr == pc
        ]
        check(len(hits) == 1, "unresolved linked target")
        section = hits[0]
    check((section, pc) in insns, "unresolved branch address")
    return section, pc


def event_key(opcode, args):
    fields = re.sub(r"PIPE_|#", "", opcode + " " + args)
    parts = re.split(r"[.,\s]+", fields.strip())
    check(
        len(parts) == 4
        and parts[1] in ("FIX", "V", "S", "M", "MTE1", "MTE2", "MTE3")
        and parts[2] in ("FIX", "V", "S", "M", "MTE1", "MTE2", "MTE3"),
        "unresolved event direction",
    )
    slot = int(parts[3], 0)
    check(
        0 <= slot <= 7 and parts[1:3] not in (["V", "S"], ["M", "MTE1"]),
        "illegal hardware event",
    )
    return parts[1], parts[2], slot


def pipe_step(state, op, opcode, args):
    """Dataflow for the reserved FB0 and direct-drain handshakes. Issue and
    consumption must agree on both direction and generation on every path."""
    pending, phase, ready = state
    if op.startswith(("SET_FLAG", "WAIT_FLAG")):
        ev = event_key(opcode, args)
        src, dst, slot = ev
        direction = (src, dst)
        special = {
            ("FIX", "MTE1"): ("", "fb-write"),
            ("MTE1", "FIX"): ("fb-read", ""),
            ("FIX", "V"): ("fix-v", "v-mte1"),
        }
        if direction == ("V", "MTE1") and (slot == 7 or phase == "v-mte1"):
            check(slot == 7, "wrong V_MTE1 erratum slot")
            special[direction] = ("v-mte1", "")
        if direction in special:
            check(phase == special[direction][0], "out-of-order FB0 or FIX handshake")
        if op.startswith("SET"):
            check(ev not in pending, "event overwritten before release")
            pending = pending | {ev}
        else:
            check(ev in pending, "unmatched event wait")
            pending = pending - {ev}
            if direction in special:
                phase = special[direction][1]
            if direction == ("M", "FIX"):
                ready = True
    elif op == "COPY_CBUF_TO_FBUF":
        check(phase == "fb-write", "FB0 write without ownership")
        phase = "fb-read"
    elif op == "COPY_MATRIX_CC_TO_UB":
        check(ready and not phase, "direct FIX drain without M->FIX")
        ready = False
        phase = "fix-v"
    elif phase and (op in TARGET or op in CALLS or op in RETURNS):
        raise ValueError("incomplete FB0 or FIX fence before competing instruction")
    return pending, phase, ready


def live_depth(insns, entries):
    """Simultaneous high water via CFG worklists + memoized call DAG summaries."""
    roots = {(s, pc) for s, labels in entries.items() for pc in labels.values()}
    seen, active, memo = set(), set(), {}

    def visit(root, vf):
        check(root in roots, "unresolved stack call")
        check(root not in active, "recursive stack call")
        if (root, vf) in memo:
            return memo[root, vf]
        active.add(root)
        work = [(root, 0, None, (frozenset(), "", False))]
        states = {}
        peak = 0
        returned = False
        while work:
            key, depth, fp, events = work.pop()
            if key in states:
                check(states[key] == (depth, fp, events), "ambiguous stack/event join")
                continue
            check(
                key in insns and (key == root or key not in roots),
                "unresolved fallthrough or veneer",
            )
            states[key] = (depth, fp, events)
            seen.add(key)
            section, pc = key
            op, opcode, args = insns[key]
            if vf:
                check(
                    not re.search(r"\b(?:X?SP|X29|FP|LOCAL|STACK)\b", args)
                    and op not in ("LD_IO", "ST_IO"),
                    "VF stack spill/reload",
                )
            events = pipe_step(events, op, opcode, args)
            if op in CALLS:
                callee = target(section, args, entries, insns)
                peak = max(
                    peak,
                    depth
                    + visit(
                        callee, vf or op == "VF_CALL" or ".vector.thread" in callee[0]
                    ),
                )
            elif op in BRANCHES:
                dest = target(section, args, entries, insns)
                conditional = op not in ("B", "BRANCH", "JMP") or "." in opcode
                if dest in roots and dest != root:
                    check(not depth and not any(events), "live frame at tail branch")
                    peak = max(peak, visit(dest, vf or ".vector.thread" in dest[0]))
                    returned = True
                else:
                    work.append((dest, depth, fp, events))
                if not conditional:
                    continue
            else:
                depth, fp = stack_delta(op, args, depth, fp)
                peak = max(peak, depth)
            if op in RETURNS:
                check(
                    not any(events) and not depth,
                    "missing event drain or unbalanced frame",
                )
                returned = True
                continue
            work.append(((section, pc + 4), depth, fp, events))
        check(returned, "no reachable return")
        active.remove(root)
        memo[root, vf] = peak
        return peak

    maximum = max(visit(root, ".vector.thread" in root[0]) for root in roots)
    check(len(seen) == len(insns), "unaccounted or dead instructions")
    check(maximum < 12288, f"maximum simultaneous live stack {maximum} B >= 12288 B")
    return maximum


def reconcile_instructions(insns, segment):
    dma = []
    events = []
    for (section, pc), (op, opcode, args) in insns.items():
        if op.startswith("COPY_"):
            dma.append([section, pc, op, args])
        if op.startswith(("WAIT_FLAG", "SET_FLAG")):
            events.append([section, pc, op, *event_key(opcode, args)])
    check(events == segment["events"], "binary event inventory mismatch")
    trace = segment["dma"]
    check(len(dma) == len(trace), "binary DMA inventory mismatch")
    for issued, row in zip(dma, trace):
        check(issued == row["instruction"], "DMA opcode/operand mismatch")
        count, blocks = row["count"], row["blocks"]
        check(1 <= count <= 4095 and 1 <= blocks <= 1024, "illegal DMA burst")
        for which in ("src", "dst"):
            offset, stride, size = row[which]
            check(
                0 <= offset <= size
                and offset % 32 == 0
                and stride >= 0
                and stride % 32 == 0
                and (count - 1) * (blocks * 32 + stride) + blocks * 32 <= size - offset,
                "DMA alignment or extent",
            )


def mobile_inventory(blob):
    """ATC 9.3 single-op IMOD: 256-byte header, partition table, one EBUC kernel.

    EBUC has a NUL-terminated kernel name and a 64-byte padded ELF payload.
    Derive both ends independently, rather than splitting on arbitrary ELF magic.
    """
    check(
        blob[:4] == b"IMOD"
        and struct.unpack_from("<II", blob, 4) == (256, 0x10000000)
        and struct.unpack_from("<I", blob, 76)[0] == len(blob) - 256,
        "invalid mobile IMOD size/version",
    )
    check(
        struct.unpack_from("<I", blob, 256)[0] == 3, "unexpected IMOD partition count"
    )
    parts = []

    def add(kind, start, end):
        check(
            end > start and start == (parts[-1]["end"] if parts else 0),
            "discontinuous IMOD inventory",
        )
        parts.append(
            dict(
                kind=kind,
                offset=start,
                end=end,
                sha256=sha(bounded(blob, start, end - start)),
            )
        )

    add("header", 0, 296)
    cur = 296
    for i in range(3):
        kind, off, size = struct.unpack_from("<III", blob, 260 + 12 * i)
        check(kind == i and off + 296 == cur and size > 0, "invalid IMOD partition")
        if i != 2:
            add("data", cur, cur + size)
        cur += size
    check(
        cur == len(blob) and blob.count(b"\x7fELF") == 1,
        "unaccounted ELF or IMOD payload",
    )
    start = parts[-1]["end"]
    tag = blob.index(b"EBUC", start)
    check(
        tag >= start + 20 and blob.count(b"EBUC", start) == 1,
        "missing/duplicate EBUC record",
    )
    kind, length, count, header, unused = struct.unpack_from("<5I", blob, tag - 20)
    check(
        (kind, length, count, unused) == (2, len(blob) - tag + 20, 1, 0)
        and header > 24,
        "invalid EBUC directory",
    )
    off = tag + header - 4
    size = struct.unpack_from("<Q", blob, tag + 4)[0]
    check(
        size % 64 == 0
        and off + size == len(blob)
        and struct.unpack_from("<II", blob, off - 8) == (2, size + 8)
        and off == blob.index(b"\x7fELF"),
        "invalid EBUC payload",
    )
    name = bounded(blob, tag + 12, off - 8 - tag - 12)
    check(
        name[-1:] == b"\0" and re.fullmatch(rb"[\w.$]+", name[:-1]),
        "invalid EBUC kernel name",
    )
    add("metadata", start, off)
    sh = struct.unpack_from("<Q", blob, off + 40)[0]
    ents, n = struct.unpack_from("<HH", blob, off + 58)
    end = off + sh + ents * n
    # ATC 9.3 can align the EBUC payload to 256 rather than 64 bytes.
    check(
        size in {((end - off + a - 1) // a) * a for a in (64, 256)}
        and end <= len(blob)
        and not any(blob[end:]),
        "invalid ELF padding",
    )
    add("elf", off, end)
    if end < len(blob):
        add("padding", end, len(blob))
    return parts, name[:-1].decode("ascii")


# Exact BiSheng spellings, split by execution domain. Do not classify arbitrary
# V-prefixed instructions as safe, or treat scalar PB launches as VF spills.
SCALAR_OPS = set(
    """ADD.f32 ADD.s64 ADDI AND.b64 BAR.ALL BAR.F BAR.MTE3 CALL CLZ.b64 CMP.EQ.s64 CMP.GE.f32
 CMP.GE.s64 CMP.GE.u64 CMP.GT.f32 CMP.GT.s64 CMP.GT.u64 CMP.LE.f32 CMP.LE.u64 CMP.LT.f32 CMP.LT.s64
 CMP.LT.u64 CMP.NE.s64 CMPN.EQ.s64 CMPN.GE.u64 CMPN.GT.u64 CMPN.LE.u64 CMPN.LT.u64 CMPN.NE.s64
 CONV.f162f32 CONV.f322f16 CONV.f322s32z CONV.s322f32 DCCI DIV.f32 DIV.u64 END FIX_L0C_TO_UB.s32
 FIX_L0C_TO_UB.f16 INSERT JUMP JUMPCI JUMPI LDP.b16 LDP.b32 LDP.b64 LD_IO.b16 LD_IO.b32 LD_IO.b64
 LD_IO.b8 LOAD_L1_TO_L0A_2D LOAD_L1_TO_L0B_2D LOAD_L1_TO_L0A_3DV2.b16 LOAD_L1_TO_L0B_3DV2.b16 MAX.f32
 MAX.s64 MIN.s64 MMAD.s8 MMAD.s8s4 MMAD.f162f16 MOV MOVEVA MOVI MOVK MOV_L1_TO_FB MOV_L1_TO_OUT_ALIGN
 MOV_L1_TO_UB MOV_OUT_TO_L1 MOV_OUT_TO_L1_ALIGN.b16 MOV_OUT_TO_L1_ALIGN.b32 MOV_OUT_TO_L1_ALIGN.b8
 MOV_OUT_TO_L1_MULTI_ND2NZ.b16 MOV_OUT_TO_UB MOV_OUT_TO_UB_ALIGN.b8 MOV_UB_TO_L1 MOV_UB_TO_OUT
 MOV_UB_TO_OUT_ALIGN MUL.f32 MUL.s64 MULI NEG.s64 NOP NOT.b64 OR.b64 PUSH_PB REM.u64 RET SBITSET0.b64
 SBITSET1.b64 SEL.b64 SFF0.b64 SHL.b64 SHLI.b64 SHR.u64 SHRI.s64 SHRI.u64 SIGNEXT.s16 SIGNEXT.s32
 SIGNEXT.s8 STI_IO.b16 STI_IO.b32 STI_IO.b64 STI_IO.b8 STP.b32 STP.b64 ST_IO.b16 ST_IO.b32 ST_IO.b64
 ST_IO.b8 SUB.f32 SUB.s64 SUBI VF VNCHWCONV.b16 XOR.b64 ZEROEXT.u16 ZEROEXT.u32 ZEROEXT.u8""".split()
)
VECTOR_OPS = set(
    """PLT.b16 PLT.b32 PLT.b8 PSET.b16 PSET.b32 PUNPACK SADD.b32 SADDI.b16 SADDI.b32 SAND.b32
 SCBZI.s16.EQ SCBZI.s16.NE SCBZI.s32.EQ SCBZI.s32.NE SCBZI.u16.EQ SCBZI.u16.NE SCBZI.u32.EQ SCBZI.u32.NE
 SCMP.s32.EQ SCMP.s32.GE SCMP.s32.GT SCMP.s32.LE SCMP.s32.LT SCMP.s32.NE SCMP.u16.LT SCMP.u32.EQ
 SCMP.u32.GE SCMP.u32.GT SCMP.u32.LE SCMP.u32.LT SCMP.u32.NE SEND SJUMPI SLD.b16 SLD.b32 SLDI.b16
 SLDI.b32 SMEM_BAR.VST_VLD SMOV.b16 SMOV.b32 SMOVI SMOVK SOR.b32 SSHLI.b32 SSHRI.u32 SSTI.b16 SSTI.b32
 SZEROEXT VABS.f16 VABS.f32 VADD.f16 VADD.f32 VADD.s16 VADD.s32 VADDS.f16 VADDS.f32 VADDS.s16 VADDS.s32
 VADDS.u32 VAG VAND.b16 VAND.b32 VAXPY.f16 VAXPY.f32 VBR.b16 VBR.b32 VCADD.f16 VCADD.f32 VCGADD.f16
 VCGADD.f32 VCGMAX.f16 VCGMAX.f32 VCI.f16 VCI.f32 VCI.s16 VCI.s32 VCMAX.f16 VCMAX.f32 VCMIN.f16 VCMIN.f32
 VCMP.EQ.f16 VCMP.EQ.f32 VCMP.EQ.s32 VCMP.GE.f16 VCMP.GE.f32 VCMP.GE.s32 VCMP.GT.f16 VCMP.GT.f32
 VCMP.GT.s32 VCMP.LE.f16 VCMP.LE.f32 VCMP.LT.f16 VCMP.LT.f32 VCMP.LT.s32 VCVTFF.f162f32 VCVTFF.f322f16
 VCVTFI.f162s32 VCVTFI.f162s8 VCVTFI.f322s32 VCVTIF.s322f16 VCVTIF.s322f32 VCVTIF.s82f16 VCVTIF.u82f16
 VDINTLV.b16 VDINTLV.b32 VDIV.f16 VDIV.f32 VDUP.b16 VDUP.b32 VDUPS.b16 VDUPS.b32 VDUPS.b8 VEXP.f16
 VEXP.f32 VGATHER2.b16 VGATHER2.b32 VINTLV.b16 VINTLV.b32 VLD VLDI VLN.f16 VLN.f32 VLOOPV2 VMAX.f16
 VMAX.f32 VMAX.s32 VMAXS.f16 VMAXS.f32 VMIN.f16 VMIN.f32 VMIN.s32 VMINS.f16 VMINS.f32 VMOV VMOV.b16
 VMOV.b32 VMUL.f16 VMUL.f32 VMULA.f16 VMULA.f32 VMULS.f16 VMULS.f32 VMULS.s16 VMULS.s32 VNEG.f16
 VNEG.f32 VOR.b16 VOR.b8 VREC.f16 VREC.f32 VSCATTER.b32 VSEL.b16 VSEL.b32 VSHRI.s16 VSHRI.s32 VSLDB
 VSQRT.f16 VSQRT.f32 VST VSTAI VSTI VSTUI VSUB.f16 VSUB.f32 VXOR.b16 VXOR.b32""".split()
)


def prefill_masks(insns, functions):
    """Must-prove the predicate at every issue, including loop re-entry.

    PLT consumes its scalar count. A different reaching predicate definition,
    including one on a back edge, kills certification. No inferred P0 default.
    """
    sites = {}
    for pc, (_, op, _, _) in insns.items():
        check(not op.upper().startswith("VSCATTER"), f"G2 VSCATTER at {pc:#x}")
    for name, root in functions.items():
        body = {p: i for p, i in insns.items() if i[0] == root}
        gathers = {
            p for p, (_, op, _, _) in body.items() if op.upper().startswith("VGATHER")
        }
        if not gathers:
            continue
        check(".vector.thread" in name, "G2 uncertified scalar VGATHER")
        edges = {}
        for p, (_, op, args, nxt) in body.items():
            successors = [] if op in ("SEND", "SJUMPI") else [nxt]
            if op.startswith(("SJUMPI", "SCBZI")):
                successors.append(int(args.split(",")[0].lstrip("#")))
            if op == "VLOOPV2":
                size = int(args.split(", ")[1].lstrip("#"))
                end = p + 4 * size
                check(size > 0 and end in body, "invalid VF loop extent")
                edges.setdefault(end, set()).add(nxt)
                successors.append(end + 4)  # zero-trip path cannot define a mask
            edges.setdefault(p, set()).update(successors)
        states = {}
        work = [(root, {})]
        while work:
            p, r = work.pop()
            check(p in body, "unresolved predicate control flow")
            if p in states:
                r = {k: v for k, v in r.items() if states[p].get(k) == v}
                if states[p] == r:
                    continue
            states[p] = r
            _, op, args, _ = body[p]
            f = args.split(", ")
            dst = f[0]
            after = r.copy()
            if re.fullmatch(r"[PS]\d+", dst) and op != "VLOOPV2":
                after.pop(dst, None)
            if op == "SMOVI" and len(f) == 2 and re.fullmatch(r"#\d+", f[1]):
                after[dst] = int(f[1][1:])
            elif op in ("PLT.b32", "PLT.b16") and len(f) == 2:
                after.pop(f[1], None)
                if r.get(f[1]) == {"PLT.b32": 64, "PLT.b16": 128}[op]:
                    after[dst] = op[4:]
            elif p in gathers:
                check(
                    op in ("VGATHER2.b32", "VGATHER2.b16")
                    and re.fullmatch(r"V\d+, \[S\d+\], V\d+, P\d+", args)
                    and r.get(f[-1]) == op.split(".")[1],
                    f"G2 partial or uncertified {op} at {p:#x}",
                )
                sites[p] = 64 if op.endswith("32") else 128
            work.extend((q, after) for q in edges[p])
        check(gathers <= states.keys(), "unproved unreachable VGATHER")
    return sorted([pc, width] for pc, width in sites.items())


def hiipu_disassemble(text, code, info):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    check(
        len(lines) > 2
        and re.fullmatch(r".+:\s+file format elf64-hiipu", lines[0])
        and lines[1] == "Disassembly of section .text:",
        "missing HiIPU disassembler banner or text",
    )
    expected = {pc: name for name, pc in info["functions"].items()}
    pc = 0
    insns = {}
    owner = None
    for line in lines[2:]:
        label = re.fullmatch(r"([0-9a-f]+) <([^>]+)>:", line)
        if label:
            check(
                int(label[1], 16) == pc
                and pc in expected
                and owner != pc
                and label[2] in (expected[pc], expected[pc] + "$local"),
                "unaccounted HiIPU symbol",
            )
            owner = pc
            vf = ".vector.thread" in expected[pc]
            continue
        check(
            owner is not None and (pc not in expected or owner == pc),
            "omitted HiIPU symbol",
        )
        m = re.fullmatch(
            r"([0-9a-f]+):\s+([0-9a-f]{8}(?:[0-9a-f]{8})?)\s+([\w.]+)(?:\s+(.*))?", line
        )
        check(
            m and int(m[1], 16) == pc,
            f"unknown or discontinuous HiIPU instruction at {pc:#x}",
        )
        raw = bytes.fromhex(m[2])[::-1]
        op = m[3]
        args = (m[4] or "").strip()
        if op != "CALL":
            args = re.sub(r"(?:^|\s+)<[^>]+>$", "", args)
        check(
            code[pc : pc + len(raw)] == raw and (len(raw) == 8) == (op == "VF"),
            "HiIPU disassembly bytes/width mismatch",
        )
        if vf:
            check(
                op in VECTOR_OPS
                and not re.search(r"\b(?:X29|X30|X?SP|FP|STACK)\b", args),
                f"VF spill, event or forbidden opcode {op} at {pc:#x}",
            )
        elif op.startswith(("WAIT_FLAG", "SET_FLAG")):
            hiipu_event(op, args)
        else:
            check(op in SCALAR_OPS, "unknown scalar HiIPU opcode " + op)
        if pc in info["relocations"]:
            check(
                not vf
                and op == "ADDI"
                and re.fullmatch(r"X(?:[0-9]|1\d|2[0-8]), X\d+, #0", args),
                "non-data runtime relocation",
            )
        insns[pc] = (owner, op, args, pc + len(raw))
        pc += len(raw)
    check(
        pc == len(code) and info["relocations"].keys() <= insns.keys(),
        "incomplete HiIPU instruction coverage",
    )
    return insns


def hiipu_event(op, args):
    m = re.fullmatch(
        r"(WAIT|SET)_FLAG(I?)([._])(MTE[123]|[MVFS])\.(MTE[123]|[MVFS])", op
    )
    check(
        m and re.fullmatch(r"#[0-7]" if m[2] else r"X(?:[0-9]|[12]\d|3[01])", args),
        "unresolved HiIPU event " + op,
    )
    src, dst = m[4], m[5]
    check(
        (src, dst) != ("M", "MTE1") and {src, dst} != {"V", "S"},
        "M_MTE1 or V<->S event " + op,
    )
    # WAIT_FLAG_V.F is the V-side receiver of SET_FLAG.F.V. The non-V
    # engine prints in producer,consumer order for both SET and WAIT.
    if m[3] == "_" and m[1] == "WAIT":
        src, dst = dst, src
    check(
        (m[3] == "_") == (src == "V" if m[1] == "SET" else dst == "V") and src != dst,
        "bad event engine " + op,
    )
    return m[1], src.replace("F", "FIX"), dst.replace("F", "FIX")


def hiipu_registers(regs, pc, op, args):
    """Constant propagation. Kill unknown writes, including the second LDP result."""
    old = regs
    regs = old.copy()
    if op == "CALL":
        return {
            r: v
            for r, v in old.items()
            if r == "LOOP3_PARA" or r.startswith("X") and 18 <= int(r[1:]) <= 28
        }
    if op == "BAR.ALL":
        regs["FB0_FENCED"] = 1
    elif op.startswith(("MOV_", "LOAD_", "MMAD", "FIX_", "VF")):
        regs.pop("FB0_FENCED", None)
    if op.startswith(
        (
            "ST",
            "CMP",
            "SET_FLAG",
            "WAIT_FLAG",
            "PUSH",
            "DCCI",
            "JUMP",
            "VF",
            "MOV_",
            "LOAD_",
            "MMAD",
            "FIX_",
        )
    ):
        return regs
    fields = args.split(", ")
    dst = fields[0]
    if dst == "LOOP3_PARA":
        check(
            op == "MOV" and len(fields) == 2 and old.get(fields[1]) == 1,
            "unknown FIX LOOP3_PARA",
        )
        regs[dst] = 1
        return regs
    if not re.fullmatch(r"X\d+", dst):
        return regs
    regs.pop(dst, None)
    if op.startswith("LDP"):
        regs.pop(fields[1], None)
    if op == "MOVI":
        check(
            len(fields) == 2
            and re.fullmatch(r"#\d+", fields[1])
            and int(fields[1][1:]) < 65536,
            "bad MOVI",
        )
        regs[dst] = int(fields[1][1:])
    if op == "MOVK" and dst in old:
        check(
            len(fields) == 3
            and fields[2] in ("#1", "#2", "#3")
            and re.fullmatch(r"#\d+", fields[1]),
            "bad MOVK",
        )
        shift = 16 * int(fields[2][1:])
        imm = int(fields[1][1:])
        check(imm < 65536, "bad MOVK immediate")
        regs[dst] = (old[dst] & ~(65535 << shift)) | (imm << shift)
    if op == "MOV":
        if fields[1] == "PC":
            regs[dst] = pc
        elif fields[1] in old:
            regs[dst] = old[fields[1]]
    if op == "SHLI.b64" and dst in old:
        shift = int(fields[1].removeprefix("#"))
        check(0 <= shift < 64, "invalid shift")
        regs[dst] = (old[dst] << shift) & ((1 << 64) - 1)
    if op == "ADD.s64" and all(x in old for x in fields[1:]):
        regs[dst] = (old[fields[1]] + old[fields[2]]) & ((1 << 64) - 1)
    return regs


def calibration_brackets(insns, funcs):
    """Recognize isolated measurement edges, never relax production fences."""
    if not any(
        n.startswith("te_pf70isaprobes_") and pc == 0 for n, pc in funcs.items()
    ):
        return set(), set()
    isolated = set()
    events = set()
    batch = set()
    for name, root in funcs.items():
        if (
            not re.search(r"5Probe9(?:syncTrialI|transfersE)", name)
            or ".vector.thread" in name
        ):
            continue
        body = [
            (pc, op, args)
            for pc, (owner, op, args, _) in insns.items()
            if owner == root
        ]
        if "syncTrial" in name:
            clocks = [
                i
                for i, (_, op, args) in enumerate(body)
                if op == "MOV" and args.endswith(", SYS_CNT")
            ]
            check(len(clocks) == 2, "missing single-edge bracket")
            lo, hi = clocks
            check(
                any(op == "BAR.ALL" for _, op, _ in body[:lo])
                and not any(
                    op.startswith(("MOV_", "LOAD_", "FIX_", "MMAD", "CALL"))
                    or (op == "VF" and i <= hi)
                    for i, (_, op, _) in enumerate(body)
                ),
                "non-isolated sync trial",
            )
            ops = [op for _, op, _ in body[lo + 1 : hi]]
            edges = [
                (pc, *hiipu_event(op, args)) for pc, op, args in body if "FLAG" in op
            ]
            if edges:
                check(
                    len(edges) == 2
                    and edges[0][1] == "SET"
                    and edges[1][1] == "WAIT"
                    and edges[0][2:] == edges[1][2:]
                    and body[lo][0] < edges[0][0] < edges[1][0] < body[hi][0]
                    and ops.count("BAR.ALL") == 1
                    and ops.index("BAR.ALL")
                    > next(i for i, x in enumerate(ops) if "WAIT" in x),
                    "unbalanced sync trial",
                )
                events.add(edges[0][2:])
                isolated.update(x[0] for x in edges)
            else:
                check(ops.count("BAR.ALL") == 2, "empty handshake bracket")
                events.add(("ALL",))
        else:
            # Repeated writes of one FB0 table, with full directional
            # ownership per write and a full barrier at both batch ends.
            for i, (pc, op, _) in enumerate(body):
                if op != "MOV_L1_TO_FB":
                    continue
                left = max(j for j in range(i) if body[j][1] == "BAR.ALL")
                right = next(
                    j for j in range(i + 1, len(body)) if body[j][1] == "BAR.ALL"
                )
                inner = body[left + 1 : right]
                check(
                    [
                        op
                        for _, op, _ in inner
                        if op.startswith(
                            ("MOV_", "FIX_", "VF", "LOAD_", "MMAD", "CALL", "JUMP")
                        )
                        or "FLAG" in op
                    ]
                    == [
                        "SET_FLAG.F.MTE1",
                        "WAIT_FLAG.F.MTE1",
                        "MOV_L1_TO_FB",
                        "SET_FLAG.MTE1.F",
                        "WAIT_FLAG.MTE1.F",
                        "JUMPCI",
                    ]
                    and inner[-1][1] == "JUMPCI"
                    and inner[0][0]
                    <= int(inner[-1][2][1:])
                    < next(p for p, o, _ in inner if o == "SET_FLAG.F.MTE1"),
                    "invalid FB0 batch",
                )
                batch.add(inner[-1][0])
    check(
        events
        == {
            tuple(x.split("_"))
            for x in (
                "V_MTE1 MTE1_V V_MTE2 MTE2_V V_MTE3 MTE3_V MTE1_MTE2 "
                "MTE2_MTE1 MTE1_MTE3 MTE3_MTE1 MTE3_MTE2 MTE1_M M_FIX FIX_V FIX_M FIX_MTE1 MTE1_FIX MTE2_S ALL"
            ).split()
        }
        and len(isolated) == 36
        and len(batch) == 1,
        "incomplete Anchor-0 handshake or FB0 classes",
    )
    return isolated, batch


def hiipu_depth(insns, info):
    funcs = info["functions"]
    targets = info["targets"] = {}
    isolated, batch = calibration_brackets(insns, funcs)
    vf = {p for name, p in funcs.items() if ".vector.thread" in name}
    scalar = set(funcs.values()) - vf
    check(0 in scalar, "missing scalar entry")
    seen = set()
    launches = set()
    active = set()
    memo = {}

    def visit(root, loop3=False):
        check(root in scalar, "unresolved CALL target")
        check(root not in active, "recursive HiIPU CALL")
        if (root, loop3) in memo:
            return memo[root, loop3]
        active.add(root)
        states = {}
        peak = 0
        returned = False
        work = [(root, 0, {"LOOP3_PARA": 1} if loop3 else {}, (frozenset(), "", False))]
        while work:
            pc, depth, regs, events = work.pop()
            check(
                pc in insns and insns[pc][0] == root,
                f"invalid HiIPU branch/fallthrough {pc:#x}",
            )
            if pc in states:
                d, r, e = states[pc]
                check(
                    (d, e) == (depth, events), f"ambiguous stack/event join at {pc:#x}"
                )
                regs = {k: v for k, v in regs.items() if r.get(k) == v}
                if regs == r:
                    continue
            states[pc] = (depth, regs, events)
            seen.add(pc)
            _, op, args, nxt = insns[pc]
            if op == "BAR.ALL" and events[1] == "fb-release":
                events = (events[0], "", events[2])
            if events[1] and op.startswith(("MOV_", "LOAD_", "MMAD", "FIX_", "VF")):
                check(
                    op == "MOV_L1_TO_FB" and events[1] == "fb-write",
                    f"competing work inside FB0 or FIX fence at {pc:#x}",
                )
            if op in ("CALL", "JUMP"):
                if re.fullmatch(r"X\d+", args):
                    imm = regs.get(args)
                    # Only the three-instruction 48-bit PC-relative materialization
                    # is qualified. A known integer elsewhere isn't a function pointer.
                    chain = [insns.get(p) for p in (pc - 12, pc - 8, pc - 4)]
                    check(
                        imm is not None
                        and 0 <= imm < 1 << 48
                        and all(i and i[0] == root for i in chain)
                        and chain[0][1] == "MOVI"
                        and chain[0][2].startswith(args + ", #")
                        and all(
                            chain[i][1] == "MOVK"
                            and re.fullmatch(args + rf", #\d+, #{i}", chain[i][2])
                            for i in (1, 2)
                        ),
                        f"unresolved {op} {args} at {pc:#x}",
                    )
                    dest = pc + 4 * (imm - (1 << 48) if imm >= 1 << 47 else imm)
                else:
                    dest = funcs.get(args.strip("<>"))
                    if dest is None:
                        m = re.fullmatch(r"(?:0x)?([0-9a-f]+)(?: <([^>]+)>)?", args)
                        check(
                            m and (not m[2] or funcs.get(m[2]) == int(m[1], 16)),
                            "unresolved direct " + op,
                        )
                        dest = int(m[1], 16)
                check(targets.setdefault(pc, dest) == dest, "ambiguous scalar call")
                if op == "JUMP":
                    work.append((dest, depth, regs, events))
                    continue
                check(not any(events), "incomplete drain before CALL")
                peak = max(peak, depth + visit(dest, "LOOP3_PARA" in regs))
            elif op in ("JUMPI", "JUMPCI"):
                check(re.fullmatch(r"#\d+", args), "unresolved jump")
                if pc in batch:
                    check(
                        events == (frozenset(), "fb-release", False),
                        "incomplete FB0 batch release",
                    )
                    work.append(
                        (
                            int(args[1:]),
                            depth,
                            dict(regs, FB0_FENCED=1),
                            (frozenset(), "", False),
                        )
                    )
                else:
                    work.append((int(args[1:]), depth, regs, events))
                if op == "JUMPI":
                    continue
            elif op == "VF":
                dest = regs.get(args.split(",")[0])
                check(dest in vf, f"unresolved VF launch at {pc:#x}")
                check(targets.setdefault(pc, dest) == dest, "ambiguous VF launch")
                launches.add(dest)
            elif op in ("RET", "END"):
                check(
                    (op == "END" and root == 0)
                    or (op == "RET" and root and depth == 0),
                    "unbalanced HiIPU return",
                )
                check(not any(events), "missing HiIPU event drain")
                returned = True
                continue
            elif op.startswith(("WAIT_FLAG", "SET_FLAG")):
                action, src, dst = hiipu_event(op, args)
                slot = int(args[1:]) if args.startswith("#") else regs.get(args)
                check(slot is not None, f"unresolved event slot at {pc:#x}")
                if pc in isolated:
                    pair = frozenset({(src, dst, slot)})
                    check(
                        events == (frozenset() if action == "SET" else pair, "", False),
                        "sync calibration slot mismatch",
                    )
                    events = (pair if action == "SET" else frozenset(), "", False)
                else:
                    events = pipe_step(
                        events,
                        action + "_FLAG",
                        f"{action}_FLAG.{src}.{dst}",
                        str(slot),
                    )
                if pc not in isolated and (action, src, dst) == ("WAIT", "MTE1", "FIX"):
                    # The cold FB0 setup must drain on both sides, even if
                    # the directional flags already balance on this path.
                    events = (events[0], "fb-release", events[2])
            elif op in ("MOV_L1_TO_FB", "FIX_L0C_TO_UB.s32", "FIX_L0C_TO_UB.f16"):
                if op.startswith("FIX_L0C_TO_UB."):
                    check(regs.get("LOOP3_PARA") == 1, "NZ2ND FIX without LOOP3_PARA=1")
                else:
                    fb = re.fullmatch(r"\[(X\d+)\], \[X\d+\], (X\d+)", args)
                    check(
                        regs.get("FB0_FENCED")
                        and fb
                        and regs.get(fb[1]) == 0
                        and regs.get(fb[2]) == 0x00100010,
                        "unfenced or unproved 2048-byte FB0 transfer",
                    )
                events = pipe_step(
                    events,
                    (
                        "COPY_CBUF_TO_FBUF"
                        if op == "MOV_L1_TO_FB"
                        else "COPY_MATRIX_CC_TO_UB"
                    ),
                    "",
                    "",
                )
            if re.search(r"\bX30\b", args):
                m = re.fullmatch(r"(X30), (X29|X30), (#\d+|X\d+)", args)
                if m and op in ("SUBI", "ADDI", "SUB.s64", "ADD.s64"):
                    val = int(m[3][1:]) if m[3].startswith("#") else regs.get(m[3])
                    check(
                        val is not None
                        and val > 0
                        and (
                            m[2] == "X30" or (not root and not depth and op == "SUBI")
                        ),
                        "dynamic X30 frame",
                    )
                    depth += val if op.startswith("SUB") else -val
                    check(
                        depth >= 0 and depth % 8 == 0,
                        "unbalanced or misaligned X30 stack",
                    )
                    peak = max(peak, depth)
                elif op.startswith(("ST_IO.", "STI_IO.", "LD_IO.")):
                    slot = re.fullmatch(r"(?!X30,)\S+, \[X30\], #(-?\d+), #0", args)
                    check(slot, "unknown X30 access")
                    offset = int(slot[1])
                    width = int(op.split(".b")[1]) // 8
                    # BiSheng saves the callee registers below SP before SUB,
                    # and reloads them after ADD. Count those live bytes too.
                    check(
                        offset + width <= depth
                        and (
                            offset >= 0 or not depth and root and -104 <= offset <= -8
                        ),
                        "out of frame X30 access",
                    )
                    peak = max(peak, depth - offset)
                else:
                    alias = re.fullmatch(r"X(?!30,)\d+, X30, (#\d+|X\d+)", args)
                    check(alias, "unknown X30 stack effect")
                    off = (
                        int(alias[1][1:])
                        if alias[1].startswith("#")
                        else regs.get(alias[1])
                    )
                    if op == "SUB.s64":
                        check(
                            root
                            and not depth
                            and args == "X29, X30, X17"
                            and off == 16,
                            "unknown HiIPU callee frame pointer",
                        )
                    else:
                        check(
                            op in ("ADDI", "ADD.s64")
                            and off is not None
                            and 0 <= off < depth,
                            "unbounded X30 stack alias",
                        )
            check(not re.search(r"\b(?:SP|XSP|FP)\b", args), "unknown frame alias")
            work.append((nxt, depth, hiipu_registers(regs, pc, op, args), events))
        check(returned, "missing HiIPU return")
        active.remove(root)
        memo[root, loop3] = peak
        return peak

    maximum = visit(0)
    check(
        {r for r, _ in memo} == scalar and launches == vf,
        "unreferenced scalar or VF symbol",
    )
    for pc, (root, op, args, nxt) in insns.items():
        if root not in vf:
            continue
        seen.add(pc)
        if op.startswith(("SJUMPI", "SCBZI")):
            dest = int(args.split(",")[0].removeprefix("#"))
            check(dest in insns and insns[dest][0] == root, "branch outside VF")
        if nxt not in insns or insns[nxt][0] != root:
            check(op == "SEND", "VF fallthrough")
    check(seen == insns.keys(), "unaccounted HiIPU instructions")
    check(maximum < 12288, f"maximum simultaneous live stack {maximum} B >= 12288 B")
    return maximum


MMADS = {"MMAD.s8", "MMAD.s8s4", "MMAD.f162f16"}
WY_SHAPES = {
    (128, 64, 0, 1, 0),
    (64, 128, 0, 0, 0),
    (128, 128, 0, 0, 1),
    (64, 128, 1, 0, 0),
    (64, 64, 0, 0, 0),
}


def cube_inventory(symbols, issues, stem, required=None):
    """Scope evidence to one scalar function, including the last symbol.

    `required` comes from the reachable AST, not from disassembly hits. In
    particular a noinline helper with an empty issue list is still checked.
    """
    starts = sorted((pc, name) for name, pc in symbols.items())
    check(
        starts and len({pc for pc, _ in starts}) == len(starts),
        "ambiguous symbol bounds",
    )
    checks = {}
    shapes = set()
    trials = set()
    for i, (start, name) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else float("inf")
        body = [op for pc, op, _ in issues if start <= pc < end]
        mads = [op for op in body if op.startswith("MMAD")]
        check(set(mads) <= MMADS, "unsupported dav-l300 MMAD in " + name)
        if ".vector.thread" in name:
            check(not mads, "MMAD in VF")
            continue
        product = re.search(
            r"7productI|(?:^|\d)(?:cube_?product|product|cube_?helper)(?:$|[IE_])",
            name,
            re.I,
        )
        expected = (required or {}).get(name, [])
        sram = stem == "pf70_isa_probes" and "5Probe9transfersE" in name
        if (
            product
            or expected
            or "9cubeTrialI" in name
            or (not sram and any(op.startswith("FIX_L0C_TO_UB.") for op in body))
        ):
            check(mads, f"G3 missing MMAD in {name} at {start:#x}")
        for op in set(expected):
            check(
                mads.count(op) >= expected.count(op), f"G3 missing {op} site in {name}"
            )
        # Do not let a different drain, even in the same entry, discharge
        # a missing issue. Paired G256 issues must precede a single FIX.
        schedule = [op for op in body if op.startswith(("MMAD", "FIX_L0C_TO_UB."))]
        if stem == "pf70_gdn_ao" and product:
            shape = re.search(
                r"7productILj(\d+)ELj(\d+)ELb([01])ELb([01])ELb([01])EE", name
            )
            check(
                shape and schedule == ["MMAD.f162f16", "FIX_L0C_TO_UB.f16"],
                f"G3 missing half WY MMAD/FIX in {name}",
            )
            shapes.add(tuple(map(int, shape.groups())))
        elif stem == "pf70_gdn_ao" and "7projectE" in name:
            check(
                schedule
                and set(schedule) == {"MMAD.s8s4", "FIX_L0C_TO_UB.s32"}
                and schedule[-1] == "FIX_L0C_TO_UB.s32"
                and all(
                    schedule[: k + 1].count("MMAD.s8s4")
                    >= schedule[: k + 1].count("FIX_L0C_TO_UB.s32")
                    for k in range(len(schedule))
                ),
                "G3 missing AO MMAD/FIX or unexpected Cube site",
            )
        elif stem == "pf70_gdn_ao" and schedule:
            check(
                not any("7productI" in s for _, s in starts)
                and set(schedule) == {"MMAD.f162f16", "FIX_L0C_TO_UB.f16"}
                and schedule[-1] == "FIX_L0C_TO_UB.f16"
                and all(
                    schedule[: k + 1].count("MMAD.f162f16")
                    >= schedule[: k + 1].count("FIX_L0C_TO_UB.f16")
                    for k in range(len(schedule))
                ),
                f"G3 missing half WY MMAD/FIX or unexpected Cube site in {name}",
            )
        elif stem == "pf70_isa_probes" and "9cubeTrialI" in name:
            args = tuple(map(int, re.findall(r"Lj(\d+)E", name)))
            check(
                len(args) == 5 and args[0] in (4, 8, 16) and args[4] in (1, 2),
                "unknown Cube calibration",
            )
            op = {4: "MMAD.s8s4", 8: "MMAD.s8", 16: "MMAD.f162f16"}[args[0]]
            drain = "FIX_L0C_TO_UB." + ("f16" if args[0] == 16 else "s32")
            check(
                args not in trials and schedule == [op] * args[4] + [drain],
                f"G3 invalid calibration issue in {name}",
            )
            trials.add(args)
        elif stem == "pf70_isa_probes" and start == 0:
            check(
                schedule
                == [
                    "MMAD.s8s4",
                    "FIX_L0C_TO_UB.s32",
                    "MMAD.s8",
                    "MMAD.s8",
                    "FIX_L0C_TO_UB.s32",
                ],
                "G3 missing inline functional W4/W8 MMAD or FIX",
            )
        if mads:
            checks[name] = mads
    check(set(required or {}) <= checks.keys(), "G3 missing noinline Cube helper")
    if stem == "pf70_isa_probes":
        check(
            len(trials) == 15 and len(checks) == 16,
            "G3 missing Cube calibration variant",
        )
    if stem == "pf70_gdn_ao":
        has_ao = any(
            "7projectE" in n and "MMAD.s8s4" in ops for n, ops in checks.items()
        )
        if any("7productI" in s for _, s in starts):
            check(
                shapes == WY_SHAPES and len(checks) == 6 and has_ao,
                "G3 missing WY specializations or AO MMAD",
            )
        else:
            has_wy = any(
                "7projectE" not in n and "MMAD.f162f16" in ops
                for n, ops in checks.items()
            )
            check(has_ao and has_wy, "G3 missing fused WY MMAD.f162f16 or AO MMAD.s8s4")
    return checks


def hiipu_proof(blob, tool):
    segments, name = mobile_inventory(blob)
    seg = next(s for s in segments if s["kind"] == "elf")
    elf = blob[seg["offset"] : seg["end"]]
    info = {}
    code = sections(elf, HIIPU, L300_FLAGS, info)[".text"][1]
    check(info["functions"].get(name) == 0, "EBUC kernel symbol mismatch")
    with tempfile.TemporaryDirectory(prefix="hiipu_") as tmp:
        obj = Path(tmp) / "kernel.o"
        obj.write_bytes(elf)
        p = subprocess.run([tool, "-d", str(obj)], capture_output=True, timeout=45)
        check(
            not p.returncode and not p.stderr,
            "llvm-objdump failed or produced diagnostics",
        )
        insns = hiipu_disassemble(p.stdout.decode(), code, info)
    masks = (
        prefill_masks(insns, info["functions"]) if name.startswith("te_pf70") else []
    )
    depth = hiipu_depth(insns, info)
    return dict(
        machine=HIIPU,
        flags=L300_FLAGS,
        segments=segments,
        kernel=name,
        symbols=info["functions"],
        gathers=masks,
        body=[[pc, *ins] for pc, ins in insns.items()],
        targets=sorted(info["targets"].items()),
        relocations=[[pc, n] for pc, n in info["relocations"].items()],
        live_stack=depth,
        text_bytes=len(code),
        instructions=len(insns),
        wide=sum(n - pc == 8 for pc, (_, _, _, n) in insns.items()),
        vf=sum(".vector.thread" in n for n in info["functions"]),
        disassembly_sha256=sha(json.dumps(insns).encode()),
        issues=[
            [pc, op, args]
            for pc, (_, op, args, _) in insns.items()
            if op.startswith(("MMAD", "MOV_", "FIX_", "LOAD_", "CALL", "VF"))
            or "FLAG" in op
        ],
    )


def audit(source, omc, manifest, objdump, resources, proof=None):
    blob = omc.read_bytes()
    check(
        len(blob) >= 16
        and blob[:4] == b"IMOD"
        and struct.unpack_from("<I", blob, 8)[0] == 0x10000000,
        "mobile IMOD 0x10000000 required",
    )
    check(b"\x7fELF" in blob, "no embedded target ELF64")
    tool = shutil.which(objdump or "llvm-objdump")
    check(tool and "llvm-objdump" in Path(tool).name, "target llvm-objdump required")
    src_bytes = expand_local_includes_bytes(Path(source))
    sidecar = manifest or Path(str(omc) + ".audit.json")
    if struct.unpack_from("<I", blob, 4)[0] == 256 or blob[
        blob.index(b"\x7fELF") + 18 :
    ][:2] == struct.pack("<H", HIIPU):
        result = hiipu_proof(blob, tool)
        result.update(
            omc_sha256=sha(blob), source_sha256=sha(src_bytes), resources=resources
        )
        result["cube"] = cube_inventory(
            result["symbols"], result["issues"], source.stem
        )
        check(
            result["kernel"].startswith("te_" + source.stem.replace("_", "") + "_"),
            "kernel/source identity mismatch",
        )
        if manifest or sidecar.exists():
            check(
                json.loads(sidecar.read_text()) == result, "stale HiIPU audit inventory"
            )
        if proof is not None:
            proof.update(result)
        return result["live_stack"]
    inventory = json.loads(sidecar.read_text())
    check(
        inventory["schema"] == 1
        and inventory["target"] == "dav-l300"
        and inventory["omc_sha256"] == sha(blob)
        and inventory["source_sha256"] == sha(src_bytes),
        "wrong target or stale compiler manifest",
    )
    check(resources == inventory["resources"], "allocation inventory mismatch")
    cursor = 0
    peaks = []
    with tempfile.TemporaryDirectory(prefix="dav_audit_") as tmp:
        for i, seg in enumerate(inventory["segments"]):
            kind, off, n = seg["kind"], seg["offset"], seg["size"]
            check(
                off == cursor
                and n > 0
                and (
                    kind == "header" and n >= 16 if not i else kind in ("data", "elf")
                ),
                "unknown, compressed or discontinuous segment",
            )
            data = bounded(blob, off, n)
            cursor += n
            check(sha(data) == seg["sha256"], "segment digest mismatch")
            if kind != "elf":
                check(b"\x7fELF" not in data, "unaccounted ELF")
                continue
            check(b"\x7fELF" not in data[4:], "unaccounted nested ELF")
            code = sections(data, inventory["machine"], inventory["flags"])
            path = Path(tmp) / f"kernel{i}.o"
            path.write_bytes(data)
            proc = subprocess.run(
                [tool, "-d", str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=45,
            )
            check(
                not proc.returncode and not proc.stderr,
                "llvm-objdump failed or produced diagnostics",
            )
            insns = disassemble(proc.stdout.decode(), code, seg["sections"])
            if source.stem.startswith("pf70_"):
                check(
                    not any(
                        op.startswith(("VGATHER", "VSCATTER"))
                        for op, _, _ in insns.values()
                    ),
                    "G2 VSCATTER or uncertified non-HiIPU VGATHER",
                )
            peaks.append(live_depth(insns, seg["sections"]))
            reconcile_instructions(insns, seg)
    check(cursor == len(blob) and peaks, "incomplete inventory or no valid target ELF")
    return max(peaks)
