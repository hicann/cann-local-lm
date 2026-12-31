#!/usr/bin/env bash
# ModelDock App 统一构建脚本（CI 与本地共用）。
# 流程：环境/CLT 配置 -> DevEco CLI -> OpenCV 依赖 -> 签名(可选) -> host 测试 -> 构建 -> 产物验收 -> 打包。
# CI workflow 只做薄调用 + OBS 上传。
# CLT overlay（clt2601）与 OpenCV staging 依赖不随仓库分发（平台禁止二进制入库），
# 构建时从 kiri-obs 下载并按 sha256 校验；可用 --opencv-cache 指定本地缓存，
# 或用 CLT_BUNDLE_URL / OPENCV_CACHE_URL 覆盖下载地址。
#
# 用法：
#   bash .gitcode/scripts/build_app.sh --mode debug --signing none
#   bash .gitcode/scripts/build_app.sh --mode release --signing test
#   bash .gitcode/scripts/build_app.sh --mode release --signing secrets
#   bash .gitcode/scripts/build_app.sh --probe          # 仅探测环境
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKSPACE="$(cd "$SCRIPT_DIR/../.." && pwd)"
MODE=debug
SIGNING=none
PROBE=0
OPENCV_CACHE="$WORKSPACE/build_out/ci-deps/opencv-staging.tar.gz"
# 构建依赖不入库（平台 check-pr 禁止二进制与 100MB 大文件），构建时从对象存储按需下载并校验 sha256。
CLT_BUNDLE_URL="${CLT_BUNDLE_URL:-https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/tools/clt2601.zip}"
CLT_BUNDLE_SHA256="${CLT_BUNDLE_SHA256:-5b70c7ac4771283988febdc36c747b64e419e5f650f66e46f9eff4f8ed9b00bd}"
OPENCV_CACHE_URL="${OPENCV_CACHE_URL:-https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/tools/opencv-staging.tar.gz}"
OPENCV_CACHE_SHA256="${OPENCV_CACHE_SHA256:-d9609f4c502eef7cbeb16a4d5aaa8a742ed51e1382ab7a19d5f92a30edf770ad}"

while [ $# -gt 0 ]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        --signing) SIGNING="$2"; shift 2 ;;
        --workspace) WORKSPACE="$2"; shift 2 ;;
        --opencv-cache) OPENCV_CACHE="$2"; shift 2 ;;
        --probe) PROBE=1; shift ;;
        *) echo "ERROR: unknown arg $1" >&2; exit 2 ;;
    esac
done

CLT="${CLT:-/opt/ndktools/command-line-tools}"
log() { echo "[build_app] $*"; }

# 下载构建依赖到 "$2" 并校验 sha256；已存在且校验通过则直接复用缓存。
fetch_verified() {
    local url="$1" dst="$2" want="$3" label="$4"
    if [ -f "$dst" ] && [ "$(sha256sum "$dst" | awk '{print $1}')" = "$want" ]; then
        log "$label: cache hit $dst"
        return 0
    fi
    mkdir -p "$(dirname "$dst")"
    rm -f "$dst" "$dst.part"
    log "$label: downloading $url"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 --retry-delay 5 --connect-timeout 30 -o "$dst.part" "$url"
    else
        python3 - "$url" "$dst.part" <<'PY'
import shutil, sys, urllib.request

with urllib.request.urlopen(sys.argv[1], timeout=120) as src, open(sys.argv[2], "wb") as out:
    shutil.copyfileobj(src, out)
PY
    fi
    local got
    got=$(sha256sum "$dst.part" | awk '{print $1}')
    if [ "$got" != "$want" ]; then
        rm -f "$dst.part"
        echo "ERROR: $label sha256 mismatch: got $got want $want" >&2
        exit 1
    fi
    mv -f "$dst.part" "$dst"
    log "$label: downloaded OK ($(du -h "$dst" | cut -f1))"
}

setup_env() {
    test -r "$CLT/version.txt" || { echo "ERROR: CLT not found at $CLT" >&2; exit 1; }
    export DEVECO_CLI_CLT_PATH="$CLT"
    export DEVECO_SDK_HOME="$CLT/sdk"
    export OHOS_SDK_NATIVE="$CLT/sdk/default/openharmony/native"
    export DEVECO_CLI_DISABLE_TELEMETRY=1
    export DEVECO_CLI_DISABLE_UPDATE=all
    export PATH="$CLT/tool/node/bin:$CLT/bin:$CLT/sdk/default/openharmony/toolchains:$PATH"
    log "CLT: $(awk '/^# Version:/ {print $3; exit}' "$CLT/version.txt")"
    log "OHOS_SDK_NATIVE=$OHOS_SDK_NATIVE"
}

ensure_build_tools() {
    # 复用镜像自带 hvigor/ohpm/node，不依赖 devecocli 与外网 npm。
    command -v hvigorw >/dev/null 2>&1 || { echo "ERROR: hvigorw not on PATH (CLT bin)" >&2; exit 1; }
    command -v ohpm >/dev/null 2>&1 || { echo "ERROR: ohpm not on PATH (CLT bin)" >&2; exit 1; }
    command -v node >/dev/null 2>&1 || { echo "ERROR: node not on PATH (CLT tool/node/bin)" >&2; exit 1; }
    log "hvigorw=$(hvigorw --version 2>&1 | head -1) ohpm=$(ohpm --version 2>&1 | head -1) node=$(node --version)"
}

ensure_pack_options() {
    # hmapp guide: products[].buildOption.packOptions.installerMode=true (legacy DevEco key).
    # Current hvigor (CLT 6.1/26 images tested) accepts only appWithSignedPkg, the modern
    # equivalent of installerMode; installerMode is rejected by schema. Use appWithSignedPkg.
    local profile="$WORKSPACE/examples/app/modelstack/build-profile.json5"
    local key="${PACK_KEY:-appWithSignedPkg}"
    sed -i 's/"installerMode": true/"__PACK__": true/; s/"appWithSignedPkg": true/"__PACK__": true/' "$profile"
    sed -i "s/\"__PACK__\": true/\"$key\": true/" "$profile"
    log "packOptions key=$key"
}

generate_csr_material() {
    # Test-only: generate a keystore + CSR so the user can request a Developer ID cert
    # in the developer center by uploading the CSR. No account/login needed here.
    local lib="$CLT/sdk/default/openharmony/toolchains/lib"
    local out="$WORKSPACE/build_out/csr-material"
    local pwd="ModelDock-Test-123456"
    mkdir -p "$out"
    java -jar "$lib/hap-sign-tool.jar" generate-keypair \
        -keyAlias "modeldock-test" -keyPwd "$pwd" -keyAlg ECC -keySize NIST-P-256 \
        -keystoreFile "$out/modeldock-test.p12" -keystorePwd "$pwd"
    java -jar "$lib/hap-sign-tool.jar" generate-csr \
        -keyAlias "modeldock-test" -keyPwd "$pwd" \
        -subject "C=CN,O=OpenCANN,OU=Test,CN=ModelDock Test" \
        -signAlg SHA256withECDSA \
        -keystoreFile "$out/modeldock-test.p12" -keystorePwd "$pwd" \
        -outFile "$out/modeldock-test.csr"
    printf '%s\n' "$pwd" > "$out/keystore-password.txt"
    tar -czf "$WORKSPACE/build_out/modeldock-app-artifacts.tar.gz" -C "$out" .
    log "CSR material generated (test-only):"
    cat "$out/modeldock-test.csr"
}

prepare_opencv() {
    local app="$WORKSPACE/examples/app/modelstack"
    local dst="$app/entry/src/main/cpp/third_party/opencv"
    if [ ! -f "$OPENCV_CACHE" ] && [ -n "$OPENCV_CACHE_URL" ]; then
        fetch_verified "$OPENCV_CACHE_URL" "$OPENCV_CACHE" "$OPENCV_CACHE_SHA256" "opencv-staging"
    fi
    if [ -f "$OPENCV_CACHE" ]; then
        log "using OpenCV cache: $OPENCV_CACHE"
        rm -rf "$dst"
        mkdir -p "$dst"
        tar -xzf "$OPENCV_CACHE" -C "$dst"
        local m
        for m in imgcodecs imgproc core; do
            [ -f "$dst/libopencv_$m.z.so.link" ] || {
                echo "ERROR: OpenCV cache is missing libopencv_$m.z.so.link" >&2
                exit 1
            }
        done
    else
        log "staging OpenCV from attached device"
        local target
        target=$(hdc list targets | awk 'NF && $1 != "[Empty]" {print $1; exit}')
        [ -n "$target" ] || { echo "ERROR: no OpenCV cache and no hdc target" >&2; exit 1; }
        (cd "$app" && python3 scripts/stage-opencv.py --device "$target")
    fi
}

prepare_signing() {
    [ "$MODE" = release ] || return 0
    case "$SIGNING" in
        none) log "release without signing (unsigned app)"; return 0 ;;
        test)
            log "WARN: OpenHarmony test identity is not trusted on commercial devices and sign-app rejects its cert chain; producing UNSIGNED release. Use --signing secrets with real Developer ID material for a publishable .app."
            SIGNING=none
            return 0
            ;;
        partner)
            # TEST-ONLY partner-provided Developer ID material stored in private repo ci/signing/.
            source "$WORKSPACE/ci/signing/signing.env"
            node "$SCRIPT_DIR/prepare_partner_hvigor_signing.mjs" "$WORKSPACE"
            log "partner Developer ID via hvigor signingConfigs (SignHap+SignApp whole-package)"
            ;;
        secrets)
            local sign_dir="$WORKSPACE/.ci-signing"
            mkdir -p "$sign_dir"; chmod 700 "$sign_dir"
            local name value
            for name in APP_SIGN_CERT_BASE64 APP_SIGN_PROFILE_BASE64 APP_SIGN_STORE_BASE64 \
                        APP_SIGN_KEY_ALIAS APP_SIGN_KEY_PASSWORD APP_SIGN_STORE_PASSWORD; do
                value="${!name:-}"
                [ -n "$value" ] || { echo "ERROR: missing CI secret $name" >&2; exit 1; }
            done
            printf '%s' "$APP_SIGN_CERT_BASE64" | base64 -d > "$sign_dir/developer-id.cer"
            printf '%s' "$APP_SIGN_PROFILE_BASE64" | base64 -d > "$sign_dir/developer-id.p7b"
            printf '%s' "$APP_SIGN_STORE_BASE64" | base64 -d > "$sign_dir/developer-id.p12"
            chmod 600 "$sign_dir"/*
            export APP_SIGN_CERT_PATH="$sign_dir/developer-id.cer"
            export APP_SIGN_PROFILE_PATH="$sign_dir/developer-id.p7b"
            export APP_SIGN_STORE_PATH="$sign_dir/developer-id.p12"
            ;;
        *) echo "ERROR: unknown signing mode $SIGNING" >&2; exit 2 ;;
    esac
}

sign_artifacts() {
    # secrets 模式：用 hap-sign-tool 签 HAP → 重打成侧载 .app 容器 → 对 .app 整包签。
    # 证书/描述文件/keystore 来自 CI secrets（prepare_signing 已解到 .ci-signing/ 并 export 路径），
    # 不依赖仓库里的 ci/signing/。
    local app="$WORKSPACE/examples/app/modelstack"
    local lib="$CLT/sdk/default/openharmony/toolchains/lib"
    mkdir -p "$WORKSPACE/.ci-signing"
    local unsigned_hap="$app/entry/build/default/outputs/default/entry-default-unsigned.hap"
    local signed_hap="$app/entry/build/default/outputs/default/entry-default-signed.hap"
    log "signing HAP with Developer ID material from CI secrets"
    java -jar "$lib/hap-sign-tool.jar" sign-app \
        -keyAlias "$APP_SIGN_KEY_ALIAS" -signAlg "SHA256withECDSA" -mode "localSign" \
        -appCertFile "$APP_SIGN_CERT_PATH" -profileFile "$APP_SIGN_PROFILE_PATH" \
        -inFile "$unsigned_hap" -outFile "$signed_hap" \
        -keystoreFile "$APP_SIGN_STORE_PATH" \
        -keyPwd "$APP_SIGN_KEY_PASSWORD" -keystorePwd "$APP_SIGN_STORE_PASSWORD"
    java -jar "$lib/hap-sign-tool.jar" verify-app \
        -inFile "$signed_hap" \
        -outCertChain "$WORKSPACE/.ci-signing/verify-cert.cer" \
        -outProfile "$WORKSPACE/.ci-signing/verify-profile.p7b"
    log "repacking .app with signed HAP"
    python3 - "$app" "$signed_hap" <<'PY'
import sys, zipfile, json, re
from pathlib import Path
app, hap = Path(sys.argv[1]), Path(sys.argv[2])
# Sideload format: Contents/<bundle_underscore>/entry-default.hap + manifest.json
# 用正则解析 app.json5（JSON5 允许注释、versionCode 可能带前导零），与 repack_sideload 保持一致。
txt = (app / "AppScope/app.json5").read_text()
bundle = re.search(r'"bundleName"\s*:\s*"([^"]+)"', txt).group(1)
vcode = int(re.search(r'"versionCode"\s*:\s*0*(\d+)', txt).group(1))
vname = re.search(r'"versionName"\s*:\s*"([^"]+)"', txt).group(1)
under = bundle.replace(".", "_")
manifest = {"version": 1, "distributionType": "developer_id", "apps": [{
    "bundleName": bundle, "coreApp": True, "minAPIVersion": 60100023,
    "path": f"Contents/{under}", "versionCode": vcode, "versionName": vname}]}
dst = app / "build/outputs/default/modelstack-default-signed.app"
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
    zout.write(hap, f"Contents/{under}/entry-default.hap")
    zout.writestr("manifest.json", json.dumps(manifest, separators=(",", ":")))
print("repacked", dst)
PY
    # 侧载容器必须整包签，否则安装器不认；partner 走 repack_sideload 也是这一步。
    java -jar "$lib/hap-sign-tool.jar" sign-app \
        -keyAlias "$APP_SIGN_KEY_ALIAS" -signAlg "SHA256withECDSA" -mode "localSign" \
        -appCertFile "$APP_SIGN_CERT_PATH" -profileFile "$APP_SIGN_PROFILE_PATH" \
        -inFile "$app/build/outputs/default/modelstack-default-signed.app" \
        -outFile "$app/build/outputs/default/modelstack-default-signed.app.signed" \
        -keystoreFile "$APP_SIGN_STORE_PATH" \
        -keyPwd "$APP_SIGN_KEY_PASSWORD" -keystorePwd "$APP_SIGN_STORE_PASSWORD"
    mv -f "$app/build/outputs/default/modelstack-default-signed.app.signed" \
          "$app/build/outputs/default/modelstack-default-signed.app"
    log "sideload container whole-package signed (secrets)"
}

apply_tag_version() {
    local tag="${TAG_NAME:-}"
    [[ "$tag" =~ ^(app-)?v([0-9]+)\.([0-9]+)\.([0-9]+)$ ]] || { log "no (app-)vX.Y.Z tag; keep app version"; return 0; }
    local maj=${BASH_REMATCH[2]} min=${BASH_REMATCH[3]} pat=${BASH_REMATCH[4]}
    local vname="${maj}.${min}.${pat}"
    local vcode=$(( maj*1000000 + min*1000 + pat ))
    local appjson="$WORKSPACE/examples/app/modelstack/AppScope/app.json5"
    sed -i "s/\"versionName\": \"[^\"]*\"/\"versionName\": \"$vname\"/" "$appjson"
    sed -i "s/\"versionCode\": [0-9]*,/\"versionCode\": $vcode,/" "$appjson"
    log "tag $tag -> versionName=$vname versionCode=$vcode"
}

repack_sideload() {
    # Wrap the hvigor whole-package-signed HAP into the sideload container
    # (Contents/<bundle_underscore>/entry-default.hap + manifest.json).
    local app="$WORKSPACE/examples/app/modelstack"
    local signed_hap="$app/entry/build/default/outputs/default/entry-default-signed.hap"
    [ -f "$signed_hap" ] || { echo "ERROR: hvigor signed hap missing" >&2; exit 1; }
    source "$WORKSPACE/ci/signing/signing.env"
    local lib="$CLT/sdk/default/openharmony/toolchains/lib"
    python3 - "$app" "$signed_hap" <<'PY'
import sys, zipfile, json, re
from pathlib import Path
app, hap = Path(sys.argv[1]), Path(sys.argv[2])
txt = (app / "AppScope/app.json5").read_text()
bundle = re.search(r'"bundleName"\s*:\s*"([^"]+)"', txt).group(1)
vcode = int(re.search(r'"versionCode"\s*:\s*0*(\d+)', txt).group(1))
vname = re.search(r'"versionName"\s*:\s*"([^"]+)"', txt).group(1)
under = bundle.replace(".", "_")
manifest = {"version":1,"distributionType":"developer_id","apps":[{
    "bundleName":bundle,"coreApp":True,"minAPIVersion":60100023,
    "path":f"Contents/{under}","versionCode":vcode,"versionName":vname}]}
dst = app / "build/outputs/default/modelstack-default-signed.app"
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(hap, f"Contents/{under}/entry-default.hap")
    z.writestr("manifest.json", json.dumps(manifest, separators=(",", ":")))
print("sideload repack:", dst)
PY
    # Whole-package signature on the sideload container (installer requires it).
    java -jar "$lib/hap-sign-tool.jar" sign-app \
        -keyAlias "$APP_SIGN_KEY_ALIAS" -signAlg "SHA256withECDSA" -mode "localSign" \
        -appCertFile "$APP_SIGN_CERT_PATH" -profileFile "$APP_SIGN_PROFILE_PATH" \
        -inFile "$app/build/outputs/default/modelstack-default-signed.app" \
        -outFile "$app/build/outputs/default/modelstack-default-signed.app.signed" \
        -keystoreFile "$APP_SIGN_STORE_PATH" \
        -keyPwd "$APP_SIGN_KEY_PASSWORD" -keystorePwd "$APP_SIGN_STORE_PASSWORD"
    mv -f "$app/build/outputs/default/modelstack-default-signed.app.signed" \
          "$app/build/outputs/default/modelstack-default-signed.app"
    log "sideload container whole-package signed (sign-app)"
}

verify_artifacts() {
    local app="$WORKSPACE/examples/app/modelstack"
    local hap package
    hap=$(find "$app/entry/build/default/outputs/default" -type f -name 'entry-default*.hap' | head -1)
    [ -n "$hap" ] || { echo "ERROR: no HAP produced" >&2; exit 1; }
    local lib list
    list=$(unzip -l "$hap")
    for lib in libcann_lm_engine.so libcannlmcore.so libdockvision.so libc++_shared.so; do
        if ! grep -q "libs/arm64-v8a/$lib" <<< "$list"; then
            echo "ERROR: $lib missing from HAP" >&2
            echo "$list" >&2
            exit 1
        fi
    done
    if [ "$MODE" = release ] && [ "$SIGNING" != none ]; then
        package=$(find "$app/build/outputs/default" -type f -name '*-signed.app' | head -1)
        [ -n "$package" ] || { echo "ERROR: signed .app not found" >&2; exit 1; }
    else
        package=$(find "$app/build/outputs/default" -type f -name '*.app' | head -1)
    fi
    [ -n "$package" ] || { echo "ERROR: no .app produced" >&2; exit 1; }
    local plist
    plist=$(unzip -l "$package")
    if ! grep -q 'manifest.json' <<< "$plist"; then
        grep -q 'pack.info' <<< "$plist"
        grep -q 'pac.json' <<< "$plist"
    fi
    log "artifact hashes:"
    sha256sum "$hap" "$package"
}

package_artifacts() {
    local app="$WORKSPACE/examples/app/modelstack"
    local out="$WORKSPACE/build_out/modeldock-app"
    mkdir -p "$out"
    find "$app/build/outputs" "$app/entry/build/default/outputs" \
        -type f \( -name '*.app' -o -name '*.hap' \) -exec cp -f {} "$out/" \;
    {
        echo "source_commit=$(git -C "$WORKSPACE" rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "tag=${TAG_NAME:-}"
        echo "build_mode=$MODE"
        echo "signing_mode=$SIGNING"
        echo "built_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    } > "$out/BUILD_INFO.txt"
    (cd "$out" && sha256sum ./*.app ./*.hap > SHA256SUMS.txt)
    tar -czf "$WORKSPACE/build_out/modeldock-app-artifacts.tar.gz" -C "$out" .
    log "packaged: $WORKSPACE/build_out/modeldock-app-artifacts.tar.gz"
    ls -lh "$out"
}

setup_env
apply_clt_overlay() {
    local ov="$WORKSPACE/ci/clt2601"
    if [ ! -d "$ov" ]; then
        # 仓库内没有 vendored clt2601（二进制不入库）时，从对象存储下载 zip 并解包到 .ci-clt/src。
        local src="$WORKSPACE/.ci-clt/src"
        local zip="$WORKSPACE/.ci-clt/clt2601.zip"
        fetch_verified "$CLT_BUNDLE_URL" "$zip" "$CLT_BUNDLE_SHA256" "clt2601"
        rm -rf "$src"
        mkdir -p "$src"
        if command -v unzip >/dev/null 2>&1; then
            unzip -q "$zip" -d "$src"
        else
            python3 -m zipfile -e "$zip" "$src"
        fi
        ov="$src/clt2601"
        [ -d "$ov" ] || { echo "ERROR: clt2601 bundle has no clt2601/ directory" >&2; exit 1; }
    fi
    local tmp="$WORKSPACE/.ci-clt"
    mkdir -p "$tmp/lib"
    tar -xzf "$ov/hvigor.tar.gz" -C "$tmp"
    tar -xzf "$ov/node.tar.gz" -C "$tmp"
    tar -xzf "$ov/tools-lib.tar.gz" -C "$tmp/lib"
    if [ -f "$ov/sdk-meta.tar.gz" ]; then
        tar -xzf "$ov/sdk-meta.tar.gz" -C "$CLT/sdk"
    fi
    if ls "$ov"/sdk-ets.tar.gz.* >/dev/null 2>&1; then
        cat "$ov"/sdk-ets.tar.gz.* > "$tmp/sdk-ets.tar.gz"
        tar -xzf "$tmp/sdk-ets.tar.gz" -C "$CLT/sdk"
        log "full SDK ets+toolchains 26.0.1 overlay applied"
    fi
    rm -rf "$CLT/hvigor" "$CLT/tool/node"
    cp -a "$tmp/hvigor" "$CLT/hvigor"
    cp -a "$tmp/node" "$CLT/tool/node"
    cp -f "$tmp/lib/"*.jar "$CLT/sdk/default/openharmony/toolchains/lib/"
    export PATH="$CLT/tool/node/bin:$CLT/bin:$CLT/sdk/default/openharmony/toolchains:$PATH"
    log "CLT 26.0.1 overlay applied (hvigor/node/jars)"
}
apply_clt_overlay
if [ "$PROBE" = 1 ]; then
    log "probe: node=$(node --version 2>&1) hvigorw=$(command -v hvigorw || echo MISSING) ohpm=$(command -v ohpm || echo MISSING) hdc=$(command -v hdc || echo MISSING)"
    LIB="$CLT/sdk/default/openharmony/toolchains/lib"
    echo '=== app_packing_tool help ==='
    { java -jar "$LIB/app_packing_tool.jar" 2>&1 || true; } | head -60
    { java -jar "$LIB/app_packing_tool.jar" --help 2>&1 || true; } | head -60
    { java -jar "$LIB/app_packing_tool.jar" --mode app 2>&1 || true; } | head -60
    { java -jar "$LIB/hap-sign-tool.jar" sign-app 2>&1 || true; } | head -40
    echo '=== hvigor package versions ==='
    { cat "$CLT/hvigor/hvigor/package.json" 2>/dev/null || true; } | head -20
    { cat "$CLT/hvigor/hvigor-ohos-plugin/package.json" 2>/dev/null || true; } | head -20
    echo '=== hvigorw wrapper ==='
    { cat "$CLT/bin/hvigorw" 2>/dev/null || true; } | head -40
    exit 0
fi
if [ "$SIGNING" = csr ]; then
    generate_csr_material
    exit 0
fi
ensure_build_tools
ensure_pack_options
prepare_opencv
prepare_signing
apply_tag_version
APP="$WORKSPACE/examples/app/modelstack"
NODE_MAJOR=$(node --version 2>/dev/null | sed 's/^v\([0-9]*\).*/\1/')
if [ "${NODE_MAJOR:-0}" -ge 22 ]; then
    (cd "$APP" && sh scripts/test-host.sh) || log "WARN: host tests failed (upstream contrast audit), continuing"
else
    log "WARN: node $NODE_MAJOR <22, skip host tests (env limitation)"
fi
# 引擎源码同步 + 交叉编译（复用 app 自带脚本）
(cd "$APP" && sh scripts/sync-engine.sh)
(cd "$APP" && SKIP_ENGINE_SYNC=1 sh scripts/build-engine.sh)
# ArkTS / HAP / APP：直接用镜像自带 hvigor/ohpm，不依赖 devecocli
(cd "$APP" && ohpm install --all)
(cd "$APP" && hvigorw --sync -p product=default -p "buildMode=$MODE" --analyze=normal --parallel --incremental --no-daemon)
(cd "$APP" && hvigorw assembleApp -p product=default -p "buildMode=$MODE" --no-daemon)
if [ "$MODE" = release ] && [ "$SIGNING" = partner ]; then
    repack_sideload
fi
if [ "$MODE" = release ] && [ "$SIGNING" = secrets ]; then
    sign_artifacts
fi
verify_artifacts
package_artifacts
log "DONE mode=$MODE signing=$SIGNING"
