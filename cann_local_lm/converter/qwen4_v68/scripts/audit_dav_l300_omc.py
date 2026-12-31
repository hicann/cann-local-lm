#!/usr/bin/env python3
"""Pre-silicon static safety gate for KirinX90 (dav-l300) AscendC kernels & .omc binaries.

Checks:
  1. .omc container integrity (IMOD mobile header 0x10000000 vs server 0x20000000) &
     embedded ELF size check (catches 64 B dead-code kernels from ASCEND_IS_AIC/AIV).
  2. Scalar stack frame audit (disassembly via llvm-objdump when available + C++ local
     array heuristic against the dav-l300 15,936 B hard scalar stack ceiling, Pitfall #81)
     and VF parameter-buffer spill check (WAIT_FLAGI.V.S / DCCI, Pitfall #66).
  3. HardEvent::M_MTE1 prohibition (Pitfall #29: 1.000 s AI Core watchdog deadlock).
  4. FixL0cToUb_Direct / copy_matrix_cc_to_ub call-site audit for transitive
     wait_flag(PIPE_FIX, PIPE_V) + SetFlag/WaitFlag<HardEvent::V_MTE1> serialization
     and absence of unsafe bare HardEvent::FIX_MTE1 (Pitfall #80).
  5. Known dav-l300 compiler/silicon hazards (ASCEND_IS_AIC/AIV, load_cbuf_to_cb_transpose,
     unguarded 64 KiB-multiple copy_gm_to_cbuf_align, MaskMergeMode::MERGING).
"""

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
from dav_l300_strict import (  # noqa: E402
    expand_local_includes,
    expand_local_includes_bytes,
)

STACK_CEILING_BYTES = 15936  # dav-l300 hard scalar stack ceiling (Pitfall #81)

TYPE_SIZES: Dict[str, int] = {
    "char": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "bool": 1,
    "short": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "half": 2,
    "__fp16": 2,
    "int": 4,
    "unsigned": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "float": 4,
    "long": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "double": 8,
    "size_t": 8,
}


def strip_cpp_comments_preserve_lines(src: str) -> List[str]:
    """Strip /* ... */ and // ... comments while keeping exact 1:1 line numbering."""
    out = []
    in_block = False
    for raw_line in src.splitlines():
        line = raw_line
        res = []
        i = 0
        n = len(line)
        in_str = False
        while i < n:
            if in_block:
                if i + 1 < n and line[i] == "*" and line[i + 1] == "/":
                    in_block = False
                    i += 2
                else:
                    i += 1
            elif in_str:
                res.append(line[i])
                if line[i] == "\\" and i + 1 < n:
                    res.append(line[i + 1])
                    i += 2
                elif line[i] == '"':
                    in_str = False
                    i += 1
                else:
                    i += 1
            else:
                if line[i] == '"':
                    in_str = True
                    res.append(line[i])
                    i += 1
                elif i + 1 < n and line[i] == "/" and line[i + 1] == "/":
                    break
                elif i + 1 < n and line[i] == "/" and line[i + 1] == "*":
                    in_block = True
                    i += 2
                else:
                    res.append(line[i])
                    i += 1
        out.append("".join(res))
    return out


def parse_const_ints(lines: List[str]) -> Dict[str, int]:
    consts: Dict[str, int] = {}
    pat_ce = re.compile(
        r"\b(?:constexpr|const)\s+(?:uint32_t|int32_t|int|unsigned|size_t)\s+(\w+)\s*=\s*(\d+)[uUlL]*\s*;"
    )
    pat_def = re.compile(r"^\s*#\s*define\s+(\w+)\s+(\d+)[uUlL]*\b")
    for ln in lines:
        for m in pat_ce.finditer(ln):
            consts[m.group(1)] = int(m.group(2))
        m2 = pat_def.match(ln)
        if m2:
            consts[m2.group(1)] = int(m2.group(2))
    return consts


def audit_cpp_stack_heuristic(
    lines: List[str], warn_bytes: int, fail_bytes: int
) -> Tuple[str, str, List[str]]:
    """Heuristic estimate of per-function local scalar arrays vs 15,936 B dav-l300 stack limit."""
    consts = parse_const_ints(lines)
    arr_pat = re.compile(
        r"\b(char|int8_t|uint8_t|bool|short|int16_t|uint16_t|half|__fp16|"
        r"int|unsigned|int32_t|uint32_t|float|long|int64_t|uint64_t|double|size_t)\s+"
        r"(\w+)\s*((?:\[[^\]]+\])+)\s*(?:=|;)"
    )
    fn_pat = re.compile(r"__aicore__.*\b(\w+)\s*\(")

    cur_fn = "<file_scope>"
    fn_stack: Dict[str, int] = {}
    fn_details: Dict[str, List[str]] = {}
    brace_depth = 0
    fn_start_depth = -1

    for idx, ln in enumerate(lines, 1):
        m_fn = fn_pat.search(ln)
        if m_fn and "{" in ln or (m_fn and not ln.strip().endswith(";")):
            cur_fn = m_fn.group(1)
            fn_start_depth = brace_depth
            fn_stack.setdefault(cur_fn, 0)
            fn_details.setdefault(cur_fn, [])

        # Skip struct/class member declarations at shallow depth & static arrays
        if "static " not in ln and "constexpr " not in ln:
            for m in arr_pat.finditer(ln):
                tname, vname, dims_str = m.group(1), m.group(2), m.group(3)
                elem_sz = TYPE_SIZES.get(tname, 4)
                total_elems = 1
                ok = True
                for dm in re.findall(r"\[([^\]]+)\]", dims_str):
                    d = dm.strip().rstrip("uUlL")
                    if d.isdigit():
                        total_elems *= int(d)
                    elif d in consts:
                        total_elems *= consts[d]
                    else:
                        ok = False
                        break
                if ok:
                    arr_bytes = elem_sz * total_elems
                    if arr_bytes >= 64:
                        fn_stack[cur_fn] = fn_stack.get(cur_fn, 0) + arr_bytes
                        fn_details.setdefault(cur_fn, []).append(
                            f"L{idx}:{vname}({arr_bytes}B)"
                        )

        brace_depth += ln.count("{") - ln.count("}")
        if fn_start_depth >= 0 and brace_depth <= fn_start_depth:
            cur_fn = "<file_scope>"
            fn_start_depth = -1

    # Add baseline context overhead estimate (~512 B for register spills/frame)
    ranked = sorted(fn_stack.items(), key=lambda kv: kv[1], reverse=True)
    top_notes: List[str] = []
    worst_single = 0
    top2_sum = 0
    if ranked:
        worst_single = ranked[0][1]
        top2_sum = ranked[0][1] + (ranked[1][1] if len(ranked) > 1 else 0)
        for name, sz in ranked[:5]:
            if sz > 0:
                dets = ", ".join(fn_details.get(name, [])[:3])
                top_notes.append(f"  fn {name}: ~{sz} B local arrays [{dets}]")

    # Estimate worst-case 2-deep call stack (+ 6.5 KiB typical kernel0 frame budget warning)
    est_bytes = top2_sum
    if est_bytes >= fail_bytes:
        return (
            "FAIL",
            f"Est. stacked local arrays {est_bytes} B >= {fail_bytes} B (ceiling {STACK_CEILING_BYTES} B)",
            top_notes,
        )
    if est_bytes >= warn_bytes or worst_single >= 2048:
        return (
            "WARN",
            f"Max fn local arrays={worst_single} B, top-2 sum={est_bytes} B (ceiling {STACK_CEILING_BYTES} B)",
            top_notes,
        )
    return (
        "PASS",
        f"Max fn local arrays={worst_single} B, top-2 sum={est_bytes} B (ceiling {STACK_CEILING_BYTES} B)",
        top_notes,
    )


def audit_m_mte1(
    raw_lines: List[str],
    clean_lines: List[str],
    allow_legacy: int,
    legacy_fns: List[str],
) -> Tuple[str, str, List[str]]:
    pat = re.compile(
        r"\bHardEvent::M_MTE1\b|(?:set_flag|wait_flag)\s*\(\s*PIPE_M\s*,\s*PIPE_MTE1\b"
    )
    fn_pat = re.compile(r"__aicore__.*\b(\w+)\s*\(")
    cur_fn = "<file_scope>"
    hits: List[Tuple[int, str, str, bool]] = []
    for idx, (raw, cln) in enumerate(zip(raw_lines, clean_lines), 1):
        m_fn = fn_pat.search(cln)
        if m_fn and not cln.strip().endswith(";"):
            cur_fn = m_fn.group(1)
        if pat.search(cln):
            is_legacy = ("AUDIT_ALLOW_LEGACY_M_MTE1" in raw) or (cur_fn in legacy_fns)
            hits.append((idx, cur_fn, cln.strip(), is_legacy))

    new_hits = [h for h in hits if not h[3]]
    legacy_hits = [h for h in hits if h[3]]
    details = [
        f"  L{ln} ({fn}): {txt[:90]}"
        + (" [known legacy]" if leg else " [NEW - FORBIDDEN]")
        for ln, fn, txt, leg in hits
    ]
    if new_hits:
        return (
            "FAIL",
            f"Found {len(new_hits)} NEW HardEvent::M_MTE1 outside known legacy site(s) {legacy_fns} (Pitfall #29 1s deadlock)",
            details,
        )
    if len(legacy_hits) > allow_legacy:
        return (
            "FAIL",
            f"Found {len(legacy_hits)} M_MTE1 in legacy site(s) > allowed cap {allow_legacy} (Pitfall #29)",
            details,
        )
    if legacy_hits:
        return (
            "PASS",
            f"0 new M_MTE1 ({len(legacy_hits)} known legacy in {', '.join(sorted(set(h[1] for h in legacy_hits)))})",
            details,
        )
    return "PASS", "0 HardEvent::M_MTE1 occurrences", []


def audit_fix_l0c_to_ub(clean_lines: List[str]) -> Tuple[str, str, List[str]]:
    """Audit every FixL0cToUb_Direct / copy_matrix_cc_to_ub call site for Pitfall #80 safety."""
    call_pat = re.compile(r"\b(FixL0cToUb_Direct|copy_matrix_cc_to_ub)\s*\(")
    def_pat = re.compile(r"\bvoid\s+FixL0cToUb_Direct\s*\(")

    sites: List[int] = []
    unsafe: List[str] = []
    warned: List[str] = []

    n = len(clean_lines)
    for idx, ln in enumerate(clean_lines):
        if def_pat.search(ln):
            continue
        m = call_pat.search(ln)
        if not m:
            continue
        # Ignore copy_matrix_cc_to_ub inside the helper definition of FixL0cToUb_Direct
        if m.group(1) == "copy_matrix_cc_to_ub":
            prev_ctx = "\n".join(clean_lines[max(0, idx - 8) : idx + 1])
            if "void FixL0cToUb_Direct" in prev_ctx:
                continue

        sites.append(idx + 1)
        # Inspect window after call site (up to 40 lines or end of macro/function)
        window_lines = clean_lines[idx : min(n, idx + 45)]
        win = "\n".join(window_lines)

        has_bad_fix_mte1 = bool(
            re.search(
                r"\bHardEvent::FIX_MTE1\b|set_flag\s*\(\s*PIPE_FIX\s*,\s*PIPE_MTE1", win
            )
        )
        has_fix_v_wait = bool(
            re.search(r"wait_flag\s*\(\s*PIPE_FIX\s*,\s*PIPE_V\b", win)
            or re.search(r"WaitFlag\s*<\s*HardEvent::FIX_V\s*>", win)
            or re.search(r"PipeBarrier\s*<\s*PIPE_ALL\s*>", win)
        )
        has_v_mte1_chain = bool(
            re.search(r"SetFlag\s*<\s*HardEvent::V_MTE1\s*>", win)
            and re.search(r"WaitFlag\s*<\s*HardEvent::V_MTE1\s*>", win)
        )
        has_pipe_all = bool(re.search(r"PipeBarrier\s*<\s*PIPE_ALL\s*>", win))
        has_l1_to_ub = bool(
            re.search(r"CopyL1ToUb_Fast|copy_cbuf_to_ubuf|LOAD_OPS", win)
        )

        if has_bad_fix_mte1:
            unsafe.append(
                f"  L{idx + 1} ({m.group(1)}): uses unsafe HardEvent::FIX_MTE1 after FIX->UB (Pitfall #80 -> use FIX->V->MTE1)"
            )
        elif not has_fix_v_wait:
            unsafe.append(
                f"  L{idx + 1} ({m.group(1)}): missing wait_flag(PIPE_FIX, PIPE_V) or PipeBarrier<PIPE_ALL> within 45 lines"
            )
        elif has_l1_to_ub and not (has_v_mte1_chain or has_pipe_all):
            warned.append(
                f"  L{idx + 1} ({m.group(1)}): L1->UB copy nearby without explicit V_MTE1(7) or PIPE_ALL fence"
            )

    if not sites:
        return "PASS", "0 FixL0cToUb_Direct / copy_matrix_cc_to_ub call sites", []
    if unsafe:
        return (
            "FAIL",
            f"{len(unsafe)}/{len(sites)} FixL0cToUb_Direct call sites FAILED Pitfall #80 check",
            unsafe + warned,
        )
    if warned:
        return (
            "WARN",
            f"{len(sites)} call sites checked; {len(warned)} advisory warnings",
            warned,
        )
    return (
        "PASS",
        f"All {len(sites)} FixL0cToUb_Direct call sites properly serialized (FIX->V->MTE1 / PIPE_ALL)",
        [],
    )


def audit_dav_l300_traps(clean_lines: List[str]) -> Tuple[str, str, List[str]]:
    fails: List[str] = []
    warns: List[str] = []

    for idx, ln in enumerate(clean_lines, 1):
        if re.search(r"\bASCEND_IS_AI[CV]\b", ln):
            fails.append(
                f"  L{idx}: ASCEND_IS_AIC/ASCEND_IS_AIV folds to dead code on dav-l300 (Pitfall #3)"
            )
        if re.search(r"\bload_cbuf_to_cb_transpose\b", ln):
            fails.append(
                f"  L{idx}: load_cbuf_to_cb_transpose throws hwts_task_exception status=0x8 on dav-l300 (use LoadData3DParamsV2Pro)"
            )
        if re.search(r"\bMaskMergeMode::MERGING\b", ln):
            fails.append(
                f"  L{idx}: MaskMergeMode::MERGING is invalid on dav-l300 (Pitfall #49)"
            )
        if re.search(
            r"copy_gm_to_cbuf_align\s*\([^;]*\b(65536|131072|196608|262144|524288)[uU]?\b",
            ln,
        ):
            warns.append(
                f"  L{idx}: copy_gm_to_cbuf_align with 64 KiB-multiple burst silently corrupts silicon (Pitfall #76)"
            )

    if fails:
        return "FAIL", f"{len(fails)} fatal dav-l300 trap(s) detected", fails + warns
    if warns:
        return "WARN", f"{len(warns)} potential dav-l300 hazard(s) detected", warns
    return "PASS", "No fatal dav-l300 static traps detected", []


def extract_embedded_elfs(blob: bytes) -> List[Tuple[int, bytes]]:
    """Locate embedded ELF64 binaries inside a compiled .omc container."""
    elfs: List[Tuple[int, bytes]] = []
    magic = b"\x7fELF"
    pos = 0
    n = len(blob)
    while True:
        off = blob.find(magic, pos)
        if off < 0 or off + 64 > n:
            break
        ei_class = blob[off + 4]
        ei_data = blob[off + 5]
        if ei_class == 2 and ei_data == 1:  # ELF64 little-endian
            e_shoff = struct.unpack_from("<Q", blob, off + 40)[0]
            e_shentsize = struct.unpack_from("<H", blob, off + 58)[0]
            e_shnum = struct.unpack_from("<H", blob, off + 60)[0]
            elf_sz = 0
            if e_shoff > 0 and e_shentsize >= 40 and 0 < e_shnum < 4096:
                end = e_shoff + e_shentsize * e_shnum
                if off + end <= n:
                    elf_sz = end
            if elf_sz == 0:
                # Fallback: estimate via program headers
                e_phoff = struct.unpack_from("<Q", blob, off + 32)[0]
                e_phentsize = struct.unpack_from("<H", blob, off + 54)[0]
                e_phnum = struct.unpack_from("<H", blob, off + 56)[0]
                if e_phoff > 0 and e_phentsize >= 56 and 0 < e_phnum < 256:
                    max_end = e_phoff + e_phentsize * e_phnum
                    for i in range(e_phnum):
                        p_off = off + e_phoff + i * e_phentsize
                        if p_off + 40 <= n:
                            seg_off, _, _, seg_filesz = struct.unpack_from(
                                "<QQQQ", blob, p_off + 8
                            )
                            max_end = max(max_end, seg_off + seg_filesz)
                    if off + max_end <= n:
                        elf_sz = max_end
            if elf_sz >= 64:
                elfs.append((off, blob[off : off + elf_sz]))
                pos = off + elf_sz
                continue
        pos = off + 4
    return elfs


def audit_omc_binary(
    omc_path: Path, objdump_bin: Optional[str], warn_bytes: int, fail_bytes: int
) -> List[Tuple[str, str, str, List[str]]]:
    results: List[Tuple[str, str, str, List[str]]] = []
    blob = omc_path.read_bytes()
    sz = len(blob)

    # 1) Header check (Pitfall #40)
    if sz >= 16 and blob[:4] == b"IMOD":
        fmt_word = struct.unpack_from("<I", blob, 8)[0]
        if fmt_word == 0x10000000:
            results.append(
                (
                    "OMC Header",
                    "PASS",
                    f"Valid Kirin mobile IMOD 0x10000000 ({sz:,} B)",
                    [],
                )
            )
        elif fmt_word == 0x20000000:
            results.append(
                (
                    "OMC Header",
                    "FAIL",
                    "Server IMOD 0x20000000 detected (Pitfall #40; recompile via atc --soc_version=KirinX90)",
                    [],
                )
            )
        else:
            results.append(
                (
                    "OMC Header",
                    "WARN",
                    f"IMOD header word=0x{fmt_word:08x} ({sz:,} B)",
                    [],
                )
            )
    else:
        results.append(
            (
                "OMC Header",
                "WARN",
                f"Non-IMOD container header ({blob[:4]!r}, {sz:,} B)",
                [],
            )
        )

    # 2) Embedded ELF size & optional llvm-objdump disassembly
    elfs = extract_embedded_elfs(blob)
    if not elfs:
        results.append(
            (
                "Embedded ELF",
                "WARN",
                "No raw ELF64 segments located in .omc (may be compressed/encrypted)",
                [],
            )
        )
        return results

    elf_details = [
        f"  ELF#{i} @0x{off:x}: {len(eb):,} B" for i, (off, eb) in enumerate(elfs)
    ]
    tiny = [len(eb) for _, eb in elfs if len(eb) <= 256]
    if tiny:
        results.append(
            (
                "Embedded ELF",
                "FAIL",
                f"Found tiny dead-code ELF ({tiny[0]} B <= 256 B, Pitfall #3 ASCEND_IS_AIC/AIV)",
                elf_details,
            )
        )
    else:
        max_elf = max(len(eb) for _, eb in elfs)
        results.append(
            (
                "Embedded ELF",
                "PASS",
                f"{len(elfs)} ELF64 blob(s), largest={max_elf:,} B",
                elf_details,
            )
        )

    od = objdump_bin or shutil.which("llvm-objdump") or shutil.which("objdump")
    if not od:
        results.append(
            (
                "ELF Disasm",
                "INFO",
                "llvm-objdump not in PATH (skipped binary stack/DCCI scan; C++ heuristic active)",
                [],
            )
        )
        return results

    max_frame = 0
    vs_waits = 0
    dcci_cnt = 0
    disasm_notes: List[str] = []
    # Match common AI Core / ARM / RISC-like SP frame decrements (e.g. ADDI SP, SP, -6840 / sub sp, sp, #6840)
    sp_pat = re.compile(
        r"\b(?:ADDI|SUB|SUBI|sub)\s+[xX]?[sS][pP]\s*,\s*[xX]?[sS][pP]\s*,\s*#?-?(0x[0-9a-fA-F]+|\d+)"
    )

    with tempfile.TemporaryDirectory(prefix="dav_l300_audit_") as td:
        for i, (_, eb) in enumerate(elfs):
            ep = Path(td) / f"elf_{i}.o"
            ep.write_bytes(eb)
            proc = subprocess.run(
                [od, "-d", str(ep)], capture_output=True, text=True, check=False
            )
            txt = proc.stdout
            if not txt:
                continue
            vs_waits += txt.count("WAIT_FLAGI.V.S")
            dcci_cnt += len(re.findall(r"\bDCCI\b", txt))
            for m in sp_pat.finditer(txt):
                raw_n = m.group(1)
                val = int(raw_n, 16) if raw_n.startswith("0x") else int(raw_n)
                if 0 < val < 1048576:
                    max_frame = max(max_frame, val)

    if max_frame > 0:
        disasm_notes.append(
            f"  Max single ELF stack frame={max_frame:,} B (ceiling {STACK_CEILING_BYTES:,} B)"
        )
    if vs_waits > 0 or dcci_cnt > 0:
        disasm_notes.append(
            f"  VF spill indicators: WAIT_FLAGI.V.S={vs_waits}, DCCI={dcci_cnt} (Pitfall #66)"
        )

    if max_frame >= fail_bytes:
        results.append(
            (
                "ELF Disasm",
                "FAIL",
                f"ELF frame {max_frame:,} B >= {fail_bytes:,} B (ceiling {STACK_CEILING_BYTES:,} B)",
                disasm_notes,
            )
        )
    elif max_frame >= warn_bytes or vs_waits > 4 or dcci_cnt > 4:
        results.append(
            (
                "ELF Disasm",
                "WARN",
                f"max_frame={max_frame:,} B, WAIT_FLAGI.V.S={vs_waits}, DCCI={dcci_cnt}",
                disasm_notes,
            )
        )
    else:
        results.append(
            (
                "ELF Disasm",
                "PASS",
                f"max_frame={max_frame:,} B, WAIT_FLAGI.V.S={vs_waits}, DCCI={dcci_cnt}",
                disasm_notes,
            )
        )

    return results


def main() -> int:
    ap = argparse.ArgumentParser(
        description="KirinX90 (dav-l300) Pre-Silicon Static Safety Audit"
    )
    ap.add_argument("kernel_cpp", help="Path to AscendC kernel .cpp source file")
    ap.add_argument(
        "omc_file", nargs="?", default=None, help="Optional path to compiled .omc file"
    )
    ap.add_argument(
        "--objdump",
        default=None,
        help="Path to llvm-objdump (auto-detected if omitted)",
    )
    ap.add_argument(
        "--allow-legacy-m-mte1",
        type=int,
        default=4,
        help="Max allowed M_MTE1 inside known legacy fn(s) (default: 4)",
    )
    ap.add_argument(
        "--legacy-m-mte1-fn",
        default="FastRouterQ8_PreloadA",
        help="Comma-separated known legacy function names allowed to hold existing M_MTE1",
    )
    ap.add_argument(
        "--stack-warn",
        type=int,
        default=10240,
        help="Stack warning threshold in bytes (default: 10240)",
    )
    ap.add_argument(
        "--stack-fail",
        type=int,
        default=14336,
        help="Stack failure threshold in bytes (default: 14336)",
    )
    ap.add_argument(
        "--strict-omc",
        action="store_true",
        help="Require dav-l300 linked inventory and complete, diagnostic-free target disassembly",
    )
    ap.add_argument(
        "--fail-on-warn", action="store_true", help="Treat every warning as a failure"
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        help="Check supplied inventory (ATC 9.3 HiIPU: derived from IMOD by default)",
    )
    ap.add_argument(
        "--write-proof",
        type=Path,
        help="Write verified HiIPU evidence for target qualification",
    )
    args = ap.parse_args()
    if args.write_proof and not args.strict_omc:
        ap.error("--write-proof requires --strict-omc")
    proof = {}
    if args.strict_omc:
        if not args.omc_file or Path(args.omc_file).suffix != ".omc":
            ap.error("--strict-omc requires MODEL.omc")
        args.fail_on_warn = True
        args.allow_legacy_m_mte1 = 0
        args.stack_fail = min(args.stack_fail, 12288)
        args.stack_warn = min(args.stack_warn, args.stack_fail, 10240)

    cpp_path = Path(args.kernel_cpp)
    if not cpp_path.is_file():
        print(f"ERROR: kernel file not found: {cpp_path}", file=sys.stderr)
        return 2

    try:
        src = expand_local_includes(cpp_path)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    raw_lines = src.splitlines()
    clean_lines = strip_cpp_comments_preserve_lines(src)

    rows: List[Tuple[str, str, str, List[str]]] = []

    st, msg, det = audit_cpp_stack_heuristic(
        clean_lines, args.stack_warn, args.stack_fail
    )
    rows.append(("Stack Budget (C++)", st, msg, det))

    legacy_fns = [x.strip() for x in args.legacy_m_mte1_fn.split(",") if x.strip()]
    st, msg, det = audit_m_mte1(
        raw_lines, clean_lines, args.allow_legacy_m_mte1, legacy_fns
    )
    rows.append(("HardEvent::M_MTE1", st, msg, det))

    st, msg, det = audit_fix_l0c_to_ub(clean_lines)
    rows.append(("FixL0cToUb Sync", st, msg, det))

    st, msg, det = audit_dav_l300_traps(clean_lines)
    rows.append(("dav-l300 Traps", st, msg, det))
    if cpp_path.stem.startswith("pf70_"):
        forbidden = [
            str(i)
            for i, line in enumerate(clean_lines, 1)
            if re.search(r"\b(?:Scatter|VSCATTER\w*)\b", line)
        ]
        rows.append(
            (
                "Prefill G2",
                "FAIL" if forbidden else "PASS",
                (
                    "forbidden Scatter lines: " + ",".join(forbidden)
                    if forbidden
                    else "no Scatter"
                ),
                [],
            )
        )

    if args.omc_file:
        omc_path = Path(args.omc_file)
        if not omc_path.is_file():
            rows.append(("OMC Binary", "FAIL", f"File not found: {omc_path}", []))
        elif args.strict_omc:
            import dav_l300_strict

            try:
                resources = dav_l300_strict.source_audit("\n".join(clean_lines))
                depth = dav_l300_strict.audit(
                    cpp_path, omc_path, args.manifest, args.objdump, resources, proof
                )
                st = (
                    "FAIL"
                    if depth >= args.stack_fail
                    else "WARN"
                    if depth >= args.stack_warn
                    else "PASS"
                )
                details = []
                if proof:
                    details = [
                        f"elf64-hiipu .text={proof['text_bytes']} B; instructions={proof['instructions']} "
                        f"(8-byte={proof['wide']}); VFs={proof['vf']}; forbidden events/spills=0",
                        "OMC SHA-256=" + proof["omc_sha256"],
                    ]
                    if cpp_path.stem.startswith("pf70_"):
                        details.append(
                            f"VSCATTER=0; certified full-width VGATHER2 sites={len(proof['gathers'])}"
                        )
                    details.extend(
                        f"{proof['symbols'][name]:#x} {name}: {', '.join(ops)}"
                        for name, ops in proof["cube"].items()
                    )
                elif args.write_proof:
                    raise ValueError("expected HiIPU evidence")
                rows.append(
                    (
                        "Strict target audit",
                        st,
                        f"live stack={depth} B; source allocations={resources}",
                        details,
                    )
                )
            except (
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                ArithmeticError,
                OSError,
                struct.error,
                subprocess.SubprocessError,
                RecursionError,
            ) as exc:
                rows.append(("Strict target audit", "FAIL", str(exc), []))
        else:
            rows.extend(
                audit_omc_binary(
                    omc_path, args.objdump, args.stack_warn, args.stack_fail
                )
            )

    print("=" * 92)
    print(
        f"dav-l300 Pre-Silicon Static Audit | {cpp_path.name}"
        + (f" + {Path(args.omc_file).name}" if args.omc_file else "")
    )
    print("=" * 92)
    print(f"{'CHECK':22s} | {'STATUS':6s} | SUMMARY")
    print("-" * 92)
    n_fail = 0
    n_warn = 0
    for name, status, summary, details in rows:
        if status == "FAIL":
            n_fail += 1
        elif status == "WARN":
            n_warn += 1
        print(f"{name:22s} | {status:6s} | {summary}")
        for d in details[:12]:
            print(f"{'':22s} | {'':6s} | {d}")
        if len(details) > 12:
            print(f"{'':22s} | {'':6s} |   ... ({len(details) - 12} more)")
    print("-" * 92)
    failed = n_fail > 0 or (args.fail_on_warn and n_warn > 0)
    if args.write_proof and not failed:
        import json

        with args.write_proof.open("x") as out:
            json.dump(proof, out, sort_keys=True, indent=2)
    verdict = "FAIL" if failed else ("PASS (WITH WARNINGS)" if n_warn > 0 else "PASS")
    print(f"OVERALL VERDICT: {verdict}  (fails={n_fail}, warnings={n_warn})")
    print("=" * 92)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
