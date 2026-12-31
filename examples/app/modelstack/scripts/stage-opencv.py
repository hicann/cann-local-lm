from pathlib import Path
import argparse
import os
import re
import tempfile
import hashlib
import shutil
import ssl
import subprocess
import urllib.request
import zipfile

VERSION = "4.5.5"
SHA256 = "fb16b734db3a28e5119d513bd7c61ef417edf3756165dc6259519bb9d23d04e2"
ROOT = Path(__file__).resolve().parents[1] / "entry/src/main/cpp/third_party/opencv"
MODULES = ("core", "imgproc", "imgcodecs")
SYSTEM_SDK_NATIVE = Path(
    "/data/service/hnp/hmos-clt.org/hmos-clt_1.0.0/sdk/default/openharmony/native"
)


def main():
    parser = argparse.ArgumentParser(
        description="Stage OpenCV headers and link-only OHOS libraries"
    )
    parser.add_argument(
        "--device",
        required=True,
        help="hdc target with matching platform OpenCV, or 'local' when building on the device itself",
    )
    parser.add_argument("--archive", type=Path, help="Local OpenCV 4.5.5 source ZIP")
    parser.add_argument("--native", type=Path, help="OpenHarmony SDK native directory")
    args = parser.parse_args()
    native = (
        args.native
        or Path(os.environ.get("DEVECO_SDK_HOME", "")) / "default/openharmony/native"
    )
    if not (native / "llvm/bin").is_dir() and (SYSTEM_SDK_NATIVE / "llvm/bin").is_dir():
        native = SYSTEM_SDK_NATIVE
    tools = native / "llvm/bin"
    if not tools.is_dir():
        raise SystemExit("Set DEVECO_SDK_HOME or pass --native <openharmony/native>")
    ROOT.mkdir(parents=True, exist_ok=True)
    archive = args.archive or ROOT / "opencv.zip"
    if not archive.exists() and not args.archive:
        cafile = "/etc/ssl/certs/cacert.pem"
        context = (
            ssl.create_default_context(cafile=cafile)
            if os.path.isfile(cafile)
            else ssl.create_default_context()
        )
        try:
            with (
                urllib.request.urlopen(
                    f"https://codeload.github.com/opencv/opencv/zip/refs/tags/{VERSION}",
                    context=context,
                ) as source,
                archive.open("wb") as out,
            ):
                shutil.copyfileobj(source, out)
        except Exception:
            archive.unlink(missing_ok=True)
            raise
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise SystemExit("OpenCV source SHA-256 mismatch")
    inc = ROOT / "include"
    with zipfile.ZipFile(archive) as source:
        for module in MODULES:
            prefix = f"opencv-{VERSION}/modules/{module}/include/"
            for name in source.namelist():
                if name.startswith(prefix) and not name.endswith("/"):
                    dst = inc / name[len(prefix) :]
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(name) as inp, dst.open("wb") as out:
                        shutil.copyfileobj(inp, out)
        (ROOT / "LICENSE").write_bytes(source.read(f"opencv-{VERSION}/LICENSE"))
    (inc / "opencv2/opencv_modules.hpp").write_text(
        "".join(f"#define HAVE_OPENCV_{m.upper()}\n" for m in MODULES), encoding="ascii"
    )
    with tempfile.TemporaryDirectory() as tmp:
        for module in MODULES:
            stage_imports(module, tools, args.device, Path(tmp))


def stage_imports(module, tools, device, tmp):
    # A basename DT_NEEDED cannot resolve these libraries in the app namespace.
    # Use the device's exports to generate link-only import libraries with
    # absolute platform SONAMEs. Neither these nor the device binaries ship.
    name = f"libopencv_{module}.z.so"
    src = "/system/lib64/chipset-sdk/" + name
    local = tmp / name
    if device == "local":
        digest = hashlib.sha256(Path(src).read_bytes()).hexdigest()
        shutil.copyfile(src, local)
    else:
        cmd = ["hdc", "-t", device]
        digest = (
            subprocess.check_output(cmd + ["shell", "sha256sum " + src])
            .split()[0]
            .decode()
        )
        subprocess.run(cmd + ["file", "recv", src, str(local)], check=True)
    if hashlib.sha256(local.read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Transfer mismatch: {name}")
    symbols = subprocess.check_output(
        [tools / "llvm-nm", "-D", "--defined-only", local], text=True
    )
    exports = re.findall(r" [TW] (_ZNK?2cv[a-zA-Z0-9_]+)$", symbols, re.MULTILINE)
    if not exports:
        raise SystemExit(f"No OpenCV symbols found in {name}")
    declarations = "".join(f"void {symbol}(void) {{}}\n" for symbol in exports)
    subprocess.run(
        [
            tools / "clang",
            "--target=aarch64-linux-ohos",
            "-x",
            "c",
            "-",
            "-nostdlib",
            "-shared",
            "-fPIC",
            "-Wl,-soname,/system/lib64/platformsdk/" + name,
            "-o",
            ROOT / (name + ".link"),
        ],
        input=declarations.encode(),
        check=True,
    )


if __name__ == "__main__":
    main()
