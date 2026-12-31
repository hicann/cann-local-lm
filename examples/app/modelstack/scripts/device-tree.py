"""Capture infiniLLM推理器 controls and perform one action against an observed node."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

root, target, before, *args = sys.argv[1:]
devices = {"q": "MODELDOCK_QXS_SERIAL", "m": "MODELDOCK_MOR_SERIAL"}
bundle = "com.hm_cannlocal.modelservicemgr"
remote = "/data/local/tmp/md7_1219/ui.json"


def flatten(tree):
    yield tree["attributes"]
    for child in tree["children"]:
        yield from flatten(child)


def run(*cmd):
    return subprocess.check_output(["hdc", "-t", serial, *cmd], encoding="utf8")


def capture(name):
    path = Path(root) / (serial + "-" + name + ".json")
    result = run("shell", f"uitest dumpLayout -b {bundle} -p {remote}")
    if "saved to" not in result:
        raise RuntimeError(result)
    run("file", "recv", remote, str(path))
    nodes = list(flatten(json.loads(path.read_text(encoding="utf8"))))
    return nodes


for key in target:
    serial = os.environ.get(devices[key], "").strip()
    if not serial:
        raise SystemExit(f"Set {devices[key]} to the target HDC serial")
    expected = {"q": "K0100", "m": "K0200"}[key]
    if (
        run("shell", "param get const.model_foundation_service.model_device").strip()
        != expected
    ):
        raise SystemExit(f"Unexpected platform for {key}, expected {expected}")
    nodes = capture(before)
    if args:
        selector, after, *wait = args
        scope, sep, label = selector.partition("/")
        if selector.startswith("picker:"):
            if not any(n.get("text") == "切换对话模型" for n in nodes):
                raise ValueError("picker closed")
            match = [
                n
                for n in nodes
                if n.get("description", "").startswith(selector[7:] + ",")
            ]
            if not match:
                match = [
                    n for n in nodes if n.get("text", "").startswith(selector[7:] + ",")
                ]
        elif sep:
            # Require one action within the smallest subtree containing this exact package.
            def find_row(tree):
                for child in tree["children"]:
                    buttons = find_row(child)
                    if buttons:
                        return buttons
                items = list(flatten(tree))
                if not any(item.get("text") == scope for item in items):
                    return []
                return [item for item in items if item.get("text") == label]

            tree = json.loads(
                (Path(root) / (serial + "-" + before + ".json")).read_text(
                    encoding="utf8"
                )
            )
            match = find_row(tree)
        else:
            match = [n for n in nodes if n.get("text") == selector]
            if not match:
                match = [
                    n for n in nodes if selector in [n.get("description"), n.get("id")]
                ]
        if len(match) > 1:
            match = [n for n in match if n.get("clickable") == "true"]
        if len(match) != 1:
            raise ValueError((selector, len(match)))
        node = match[0]
        x, y, right, bottom = map(int, re.findall(r"-?\d+", node["bounds"]))
        action = f"uitest uiInput click {(x + right) // 2} {(y + bottom) // 2}"
        with (Path(root) / "actions.jsonl").open("a", encoding="utf8") as log:
            print(
                json.dumps(
                    [serial, before, selector, node["bounds"], action, after],
                    ensure_ascii=False,
                ),
                file=log,
            )
        run("shell", action)
        time.sleep(float(wait[0]) if wait else 0.8)
        nodes = capture(after)
    print(
        key,
        [
            n.get("text") or n.get("description") or n.get("id")
            for n in nodes
            if n.get("text") or n.get("description") or n.get("id")
        ],
    )
