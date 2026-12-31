"""Stage v7 headers/libraries or verify the finished HAP. Debug overrides are build-time only."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import zipfile

app = Path(__file__).resolve().parents[1]
repo = app.parents[2]
main = app / "entry/src/main"
pins = {
    "libcann_lm_engine.so": "c8999c78ccb951669f9142fd364eb8db739a5d410071ebe9cf20876cc386ce59",
    "libc++_shared.so": "f69947af100b652e349ae51e4a4888bcc7a327db9085272d318176ef1782bf0f",
}
parser = argparse.ArgumentParser()
parser.add_argument("engine", type=Path, help="deliverables-v7/engine")
parser.add_argument(
    "--debug-engine", type=Path, help="also set MODELDOCK_DEBUG_ENGINE for Debug CMake"
)
parser.add_argument("--hap", type=Path)
args = parser.parse_args()
sources = {name: args.engine / name for name in pins}
if args.debug_engine:
    if (
        not args.hap
        and Path(os.environ.get("MODELDOCK_DEBUG_ENGINE", "")).resolve()
        != args.debug_engine.resolve()
    ):
        raise SystemExit("Set MODELDOCK_DEBUG_ENGINE to the selected Debug file")
    name = "libcann_lm_engine.so"
    sources[name] = args.debug_engine.resolve(strict=True)
    pins[name] = hashlib.sha256(sources[name].read_bytes()).hexdigest()

for name, path in sources.items():
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != pins[name]:
        raise SystemExit(f"{path}: unexpected SHA256 {actual}")
    print(path, actual)
if args.hap:
    with zipfile.ZipFile(args.hap) as hap:
        for name, digest in pins.items():
            paths = [p for p in hap.namelist() if p.endswith("/" + name)]
            if (
                paths != ["libs/arm64-v8a/" + name]
                or hashlib.sha256(hap.read(paths[0])).hexdigest() != digest
            ):
                raise SystemExit(f"bad HAP library: {name} {paths}")
    print("Verified", args.hap)
else:
    libs = main / "libs/arm64-v8a"
    libs.mkdir(parents=True, exist_ok=True)
    for name, path in sources.items():
        target = libs / name
        if (
            not target.is_file()
            or hashlib.sha256(target.read_bytes()).hexdigest() != pins[name]
        ):
            shutil.copyfile(path, target)
    third = main / "cpp/third_party"
    # The public branch adds a speculative API that the pinned v7 library does not export.
    # Stage only the v7 declarations and reject any other ABI drift, even in a shallow clone.
    api = Path("cann_local_lm/engine/api/c/c_api.h")
    header = (repo / api).read_bytes()
    start = header.find(
        b"typedef struct {\n    bool enabled;\n    const char* verify_omc_path;"
    )
    if start >= 0:
        end = header.index(b"// Highest safe prompt-state reuse level", start)
        header = header[:start] + header[end:]
    if (
        hashlib.sha256(header).hexdigest()
        != "10be5fcbb047033701c80e459ab1456e95885e2eeacc99c3d91bbf68aa5d49a7"
    ):
        raise SystemExit("C API header differs from the v7 archive")
    (third / api).parent.mkdir(parents=True, exist_ok=True)
    (third / api).write_bytes(header)
    shutil.copytree(
        repo / "executorch_npu/third_party/nlohmann_json/include",
        third / "json/include",
        dirs_exist_ok=True,
    )
