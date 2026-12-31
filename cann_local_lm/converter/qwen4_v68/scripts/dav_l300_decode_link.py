"""Bind the bounded Decode event proof to an independently regenerated ATC image.

The event loops are strength-reduced, unrolled, rotated and outlined by
BiSheng. Counting static SETs and WAITs or assigning a wildcard to unknown
registers cannot prove their ownership. Use CANN 9.3 as the trusted compiler:
rebuild the precise checked source in a fresh cache and compare *all* text,
function locations and relocation targets. No manifest may supply that match.
Check the fixed hardware handshakes additionally on the linked control flow.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from dav_l300_strict import HIIPU, L300_FLAGS, check, mobile_inventory, sections, sha


def replay(source, vendor, opp, layout, tool, code, info, kernel):
    check(
        opp and layout,
        "Decode requires --decode-opp and --decode-layout for fresh ATC event replay",
    )
    sdk = Path(tool).resolve().parents[3]
    atc = sdk / "bin/atc"
    check(
        sdk.name == "cann-9.3.0"
        and atc.is_file()
        and (sdk / "tools/bisheng_compiler/bin/llvm-objdump").resolve()
        == Path(tool).resolve(),
        "Decode requires the CANN 9.3.0 target toolchain",
    )
    package = opp.resolve() / "vendors" / vendor
    dynamic = Path("op_impl/ai_core/tbe") / (vendor + "_impl") / "dynamic"
    cpp = dynamic / (vendor + ".cpp")
    check(
        (package / cpp).read_bytes() == source.read_bytes(),
        "stale Decode vendor source",
    )
    with tempfile.TemporaryDirectory(prefix="decode_link_") as td:
        root = Path(td)
        private = root / "opp"
        for item in (sdk / "opp").iterdir():
            if item.name != "vendors":
                private.mkdir(exist_ok=True)
                (private / item.name).symlink_to(item)
        copy = private / "vendors" / vendor
        shutil.copytree(package, copy)
        (private / "vendors/config.ini").write_text("load_priority=" + vendor + "\n")
        for other in (copy / dynamic).glob("*.cpp"):
            if other != copy / cpp:
                # Some DF2 packages retain the old filename as a copy.
                check(
                    other.read_bytes() == source.read_bytes(),
                    "ambiguous dynamic implementation",
                )
                other.unlink()
        (copy / cpp).write_bytes(source.read_bytes())
        env = dict(
            os.environ,
            ASCEND_OPP_PATH=str(private),
            ASCEND_CUSTOM_OPP_PATH=str(copy),
            IGNORE_INFER_ERROR="1",
        )
        for var in ("TMPDIR", "ASCEND_WORK_PATH", "ASCEND_CACHE_PATH"):
            (root / var).mkdir()
            env[var] = str(root / var)
        (root / "out").mkdir()
        (root / "meta").mkdir()
        (root / "layout.json").write_bytes(layout.read_bytes())
        proc = subprocess.run(
            [
                str(atc),
                "--singleop=./layout.json",
                "--soc_version=KirinX90",
                "--op_debug_level=3",
                "--op_compiler_cache_mode=disable",
                "--debug_dir=" + str(root / "meta"),
                "--output=" + str(root / "out"),
            ],
            cwd=root,
            env=env,
            capture_output=True,
            timeout=240,
        )
        check(
            not proc.returncode,
            "independent Decode ATC compile failed: "
            + (proc.stdout + proc.stderr)[-500:].decode(errors="replace"),
        )
        images = list((root / "out").glob("*.omc"))
        check(len(images) == 1, "ambiguous ATC event replay")
        blob = images[0].read_bytes()
        parts, name = mobile_inventory(blob)
        seg = next(s for s in parts if s["kind"] == "elf")
        elf = blob[seg["offset"] : seg["end"]]
        meta = list((root / "meta").rglob("te_*.json"))
        check(
            len(meta) == 1 and meta[0].with_suffix(".o").read_bytes() == elf,
            "missing ATC kernel replay object",
        )
        manifest = json.loads(meta[0].read_bytes())
        check(
            manifest["kernelName"] == name
            and manifest["sha256"] == sha(elf)
            and name.startswith("te_" + vendor.replace("_", "") + "_"),
            "wrong replay kernel",
        )
        other = {}
        text = sections(elf, HIIPU, L300_FLAGS, other)[".text"][1]

        # The generated name contains the ATC build ID, not executable data.
        def symbols(table, entry):
            return (
                {
                    n.replace(entry, "@entry"): pc
                    for n, pc in table["functions"].items()
                },
                {
                    pc: (kind, n.replace(entry, "@entry"))
                    for pc, (kind, n) in table["relocations"].items()
                },
            )

        check(
            text == code and symbols(other, name) == symbols(info, kernel),
            "Decode ATC replay differs from linked image",
        )
        check(
            (copy / cpp).read_bytes() == source.read_bytes(),
            "changed Decode TU during replay",
        )
        return sha(text)


def step(state, op, event):
    """Track direct FIX, FB0 and compiler scalar fences at every CFG join.

    Non-immediate F.MTE1/MTE1.F are also used by attention's L1 ping-pong,
    unlike the immediate FB0 interlock. Do not confuse their generations.
    """
    pending, phase, ready = state
    if event:
        action, edge, slot, immediate = event
        if edge == "S_MTE3":
            check(immediate and slot == 7, "unexpected scalar DMA interlock")
            check(
                (action == "SET") == ("scalar" not in pending),
                "unbalanced scalar DMA interlock",
            )
            pending = pending ^ {"scalar"}
        if edge in ("FIX_MTE1", "MTE1_FIX") and immediate:
            check(slot == 0, "wrong FB0 event")
            expected, phase = {
                ("SET", "FIX_MTE1"): ("", "grant"),
                ("WAIT", "FIX_MTE1"): ("grant", "write"),
                ("SET", "MTE1_FIX"): ("read", "publish"),
                ("WAIT", "MTE1_FIX"): ("publish", ""),
            }[action, edge]
            check(state[1] == expected, "out-of-order FB0 interlock")
        elif edge == "M_FIX" and action == "WAIT":
            check(not ready, "unconsumed M->FIX")
            ready = True
        elif edge in ("FIX_M", "FIX_MTE1") and action == "SET":
            # A predicated L1 store can be skipped, but its ownership is
            # still returned to M. M_FIX was consumed by WAIT, not the DMA.
            check(phase in ("", "fix"), "interrupted FIX transfer")
            ready = False
        elif edge == "FIX_V":
            if action == "SET" and immediate and slot == 2 and ready and not phase:
                # HC orders L0B reuse through M->FIX(2)->V(2) without a DMA.
                ready = False
                phase = "fix"
            check(
                phase == ("fix" if action == "SET" else "vector"),
                "missing direct FIX producer",
            )
            phase = "vector" if action == "SET" else "fence"
        elif edge == "V_MTE1" and (phase in ("fence", "drain") or slot == 7):
            check(
                phase == ("fence" if action == "SET" else "drain") and slot == 7,
                "unresolved or wrong direct FIX drain slot",
            )
            phase = "drain" if action == "SET" else ""
        else:
            check(not phase, "interrupted FIX handshake")
    elif op.startswith("FIX_L0C_TO_"):
        check(ready and not phase, "FIX without M->FIX ownership")
        if op == "FIX_L0C_TO_UB.s32":
            ready = False
            phase = "fix"
        # For predicated L1 writes, the grant ends at the first release
        # to either M or MTE1, including paths where the copy was skipped.
    elif op == "MOV_L1_TO_FB" and phase == "write":
        phase = "read"
    return pending, phase, ready
