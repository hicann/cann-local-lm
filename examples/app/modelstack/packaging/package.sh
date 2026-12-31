#!/bin/sh
# infiniLLM推理器 — 分发包打包脚本
#
# 用法：
#   sh packaging/package.sh [输出父目录]
#
# 输出（默认父目录为 <项目>/dist）：
#   <输出父目录>/infiniLLM推理器-安装包/          # 安装包目录
#   <输出父目录>/infiniLLM推理器-安装包.zip       # 同名压缩包
#
# 可选环境变量：
#   HAP=<path>             指定已签名 HAP
#                          （默认 entry/build/default/outputs/default/entry-default-signed.hap）
#   HAP_SIGN_TOOL=<path>   指定 SDK 的 hap-sign-tool（默认自动查找）
#
# 流程：校验 HAP 签名并解析 profile → 生成 README → 复制 HAP/脚本/说明 → 生成 zip
set -eu

PROJ_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PACKAGE_NAME="infiniLLM推理器-安装包"
PACKAGING_DIR="$PROJ_ROOT/packaging"
DOCS_DIR="$PROJ_ROOT/docs"
HAP="${HAP:-$PROJ_ROOT/entry/build/default/outputs/default/entry-default-signed.hap}"
OUT_PARENT="${1:-$PROJ_ROOT/dist}"

usage() {
  cat <<'EOF'
用法：sh packaging/package.sh [输出父目录]

默认输出到 <项目>/dist/：
  <输出父目录>/infiniLLM推理器-安装包/
  <输出父目录>/infiniLLM推理器-安装包.zip

参数：
  输出父目录           输出位置；可传 "$HOME/Desktop" 直接更新桌面安装包

环境变量：
  HAP=<path>           指定已签名 HAP（默认 entry/build/default/outputs/default/entry-default-signed.hap）
  HAP_SIGN_TOOL=<path> 指定 hap-sign-tool（默认在 SDK 常见路径查找）
EOF
}

say() { printf '%s\n' "$*"; }
warn() { printf '[packaging] 警告：%s\n' "$*" >&2; }
die() { printf '[packaging] 错误：%s\n' "$*" >&2; exit 1; }

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
esac

case "$HAP" in
  *unsigned*) die "需要已签名的 HAP，拒绝打包未签名文件：$HAP" ;;
esac
[ -f "$HAP" ] || die "找不到 HAP：$HAP（先运行 sh scripts/build.sh 生成 signed HAP，或用 HAP=<路径> 指定）"
for f in "$PACKAGING_DIR/install.sh" "$PACKAGING_DIR/install.bat" "$PACKAGING_DIR/README.template.md" "$DOCS_DIR/manual-model-import.md" "$PROJ_ROOT/PRIVACY.md" "$PROJ_ROOT/TERMS.md" "$PROJ_ROOT/licenses/README.md"; do
  [ -f "$f" ] || die "缺少打包源文件：$f"
done
command -v zip >/dev/null 2>&1 || die "未找到 zip 命令，请安装 zip 后再打包。"
command -v mktemp >/dev/null 2>&1 || die "未找到 mktemp 命令。"

# ---------- 临时目录（/tmp 不可写时回退到 ~/.cache） ----------
TMP_BASE="${TMPDIR:-}"
if [ -z "$TMP_BASE" ] || ! mkdir -p "$TMP_BASE" 2>/dev/null || [ ! -w "$TMP_BASE" ]; then
  TMP_BASE="${HOME}/.cache"
fi
mkdir -p "$TMP_BASE" || die "无法创建临时目录：$TMP_BASE"
TMP_BASE=${TMP_BASE%/}
TMP_DIR=$(mktemp -d "${TMP_BASE}/modeldock-package.XXXXXX") || die "创建临时目录失败：$TMP_BASE"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT HUP INT TERM

# ---------- 工具函数 ----------
format_local() {
  ts=$1
  d=""
  if d=$(date -d "@$ts" "+%Y-%m-%d %H:%M" 2>/dev/null) && [ -n "$d" ]; then
    printf '%s' "$d"
  elif d=$(date -r "$ts" "+%Y-%m-%d %H:%M" 2>/dev/null) && [ -n "$d" ]; then
    printf '%s' "$d"
  else
    printf '%s' "$ts"
  fi
}

format_beijing() {
  ts=$1
  d=""
  if d=$(TZ=Asia/Shanghai date -d "@$ts" "+%Y-%m-%d %H:%M" 2>/dev/null) && [ -n "$d" ]; then
    printf '%s（北京时间）' "$d"
  elif d=$(TZ=Asia/Shanghai date -r "$ts" "+%Y-%m-%d %H:%M" 2>/dev/null) && [ -n "$d" ]; then
    printf '%s（北京时间）' "$d"
  else
    printf '%s' "$ts"
  fi
}

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d' ' -f1
  elif command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha256 "$1" | sed 's/^.* //'
  else
    return 1
  fi
}

sed_escape() {
  printf '%s' "$1" | sed 's/[\\&|]/\\&/g'
}

find_hap_sign_tool() {
  if [ -n "${HAP_SIGN_TOOL:-}" ]; then
    if [ -x "$HAP_SIGN_TOOL" ]; then printf '%s\n' "$HAP_SIGN_TOOL"; return 0; fi
    return 1
  fi
  if [ -n "${OHOS_SDK_NATIVE:-}" ]; then
    p="${OHOS_SDK_NATIVE%/}/../toolchains/lib/hap-sign-tool"
    if [ -x "$p" ]; then printf '%s\n' "$p"; return 0; fi
  fi
  for p in \
    "/data/service/hnp/hmos-clt.org/hmos-clt_1.0.0/sdk/default/openharmony/toolchains/lib/hap-sign-tool" \
    /data/service/hnp/hmos-clt.org/*/sdk/default/openharmony/toolchains/lib/hap-sign-tool \
    "$HOME/OpenHarmony/Sdk/"*/toolchains/lib/hap-sign-tool \
    "$HOME/Library/Huawei/Sdk/openharmony/"*/toolchains/lib/hap-sign-tool \
    "$HOME/Huawei/Sdk/openharmony/"*/toolchains/lib/hap-sign-tool \
    "/Applications/DevEco-Studio.app/Contents/sdk/default/openharmony/toolchains/lib/hap-sign-tool"; do
    if [ -x "$p" ]; then printf '%s\n' "$p"; return 0; fi
  done
  return 1
}

# ---------- 1. 校验签名并解析 HAP 内嵌 profile ----------
SIGN_TYPE="未解析"
SIGN_DEVICE_IDS="（未能从 profile 解析设备白名单）"
SIGN_VALID_UNTIL="（未能从 profile 解析）"
SIGN_TOOL=$(find_hap_sign_tool || true)

if [ -n "$SIGN_TOOL" ]; then
  say "== 校验 HAP 签名并解析 profile =="
  if "$SIGN_TOOL" verify-app -inFile "$HAP" -outCertChain "$TMP_DIR/cert.cer" -outProfile "$TMP_DIR/profile.p7b" \
      > "$TMP_DIR/verify-app.log" 2>&1; then
    if "$SIGN_TOOL" verify-profile -inFile "$TMP_DIR/profile.p7b" -outFile "$TMP_DIR/profile.json" \
        > "$TMP_DIR/verify-profile.log" 2>&1; then
      profile="$TMP_DIR/profile.json"
      t=$(grep -o '"type"[[:space:]]*:[[:space:]]*"[^"]*"' "$profile" | head -1 || true)
      if [ -n "$t" ]; then
        SIGN_TYPE=$(printf '%s' "$t" | sed 's/^.*:[[:space:]]*"//; s/"$//')
      fi
      na=$(grep -o '"not-after"[[:space:]]*:[[:space:]]*[0-9]*' "$profile" | head -1 || true)
      if [ -n "$na" ]; then
        na=$(printf '%s' "$na" | sed 's/^.*:[[:space:]]*//')
        SIGN_VALID_UNTIL=$(format_beijing "$na")
      fi
      ids=$(grep -o '"device-ids"[[:space:]]*:[[:space:]]*\[[^]]*\]' "$profile" | head -1 || true)
      if [ -n "$ids" ]; then
        ids=$(printf '%s' "$ids" | sed 's/^.*\[//; s/\].*$//; s/"//g; s/[[:space:]]//g; s/,/ /g')
      fi
      if [ -n "$ids" ]; then
        SIGN_DEVICE_IDS="$ids"
      else
        SIGN_DEVICE_IDS="（profile 未列出设备 UDID：release 签名或不绑定设备）"
      fi
    else
      warn "verify-profile 失败，profile 信息未能解析（见 $TMP_DIR/verify-profile.log）"
    fi
  else
    cat "$TMP_DIR/verify-app.log" >&2
    die "HAP 签名校验失败，拒绝打包：$HAP"
  fi
else
  warn "未找到 hap-sign-tool（可用 HAP_SIGN_TOOL 指定），跳过签名校验与 profile 解析；README 中的签名信息将保留提示占位。"
fi

# ---------- 2. 版本 / 大小 / 校验值 / 时间 ----------
app_json="$PROJ_ROOT/AppScope/app.json5"
version_name=$(sed -n 's/.*"versionName"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$app_json" | head -1 || true)
version_code=$(sed -n 's/.*"versionCode"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$app_json" | head -1 || true)
VERSION="${version_name:-unknown}（versionCode ${version_code:-unknown}）"

HAP_SIZE_BYTES=$(wc -c < "$HAP" | tr -d ' \t\r\n')
if ! HAP_SHA256=$(sha256_file "$HAP"); then
  die "无法计算 HAP 的 SHA-256（缺少 sha256sum / shasum / openssl）"
fi

if mtime=$(stat -c %Y "$HAP" 2>/dev/null); then
  :
elif mtime=$(stat -f %m "$HAP" 2>/dev/null); then
  :
else
  mtime=""
fi
if [ -n "$mtime" ]; then
  BUILD_TIME=$(format_local "$mtime")
else
  BUILD_TIME=$(date '+%Y-%m-%d %H:%M')
fi

# ---------- 3. 组装输出目录 ----------
mkdir -p "$OUT_PARENT" || die "无法创建输出目录：$OUT_PARENT"
OUT_PARENT=$(CDPATH= cd -- "$OUT_PARENT" && pwd)
OUT_DIR="$OUT_PARENT/$PACKAGE_NAME"
OUT_ZIP="$OUT_PARENT/$PACKAGE_NAME.zip"

rm -rf "$OUT_DIR"
rm -f "$OUT_ZIP"
mkdir -p "$OUT_DIR"

cp -p "$HAP" "$OUT_DIR/entry-default-signed.hap"
cp "$PACKAGING_DIR/install.sh" "$OUT_DIR/install.sh"
chmod 755 "$OUT_DIR/install.sh"
tr -d '\r' < "$PACKAGING_DIR/install.bat" | sed 's/$/\r/' > "$OUT_DIR/install.bat"
cp "$DOCS_DIR/manual-model-import.md" "$OUT_DIR/手动导入模型说明.md"
mkdir -p "$OUT_DIR/文档"
cp "$PROJ_ROOT/PRIVACY.md" "$OUT_DIR/文档/隐私说明.md"
cp "$PROJ_ROOT/TERMS.md" "$OUT_DIR/文档/使用条款.md"
cp "$PROJ_ROOT/licenses/README.md" "$OUT_DIR/文档/第三方组件与许可.md"
cp -R "$PROJ_ROOT/licenses" "$OUT_DIR/licenses"
printf '%s  %s\n' "$HAP_SHA256" "entry-default-signed.hap" > "$OUT_DIR/SHA256SUMS.txt"

VERSION_E=$(sed_escape "$VERSION")
BUILD_TIME_E=$(sed_escape "$BUILD_TIME")
SIGN_TYPE_E=$(sed_escape "$SIGN_TYPE")
SIGN_DEVICE_IDS_E=$(sed_escape "$SIGN_DEVICE_IDS")
SIGN_VALID_UNTIL_E=$(sed_escape "$SIGN_VALID_UNTIL")

sed \
  -e 's|([.][.]/docs/manual-model-import[.]md)|(手动导入模型说明.md)|g' \
  -e "s|@@VERSION@@|$VERSION_E|g" \
  -e "s|@@HAP_SIZE_BYTES@@|$HAP_SIZE_BYTES|g" \
  -e "s|@@HAP_SHA256@@|$HAP_SHA256|g" \
  -e "s|@@BUILD_TIME@@|$BUILD_TIME_E|g" \
  -e "s|@@SIGN_TYPE@@|$SIGN_TYPE_E|g" \
  -e "s|@@SIGN_DEVICE_IDS@@|$SIGN_DEVICE_IDS_E|g" \
  -e "s|@@SIGN_VALID_UNTIL@@|$SIGN_VALID_UNTIL_E|g" \
  "$PACKAGING_DIR/README.template.md" > "$OUT_DIR/README.md"

if grep -q '@@[A-Z_]*@@' "$OUT_DIR/README.md"; then
  warn "README.md 中仍有未替换的占位符，请检查 README.template.md"
fi

( cd "$OUT_PARENT" && zip -r -q "$PACKAGE_NAME.zip" "$PACKAGE_NAME" ) || die "创建 zip 失败"

# ---------- 4. 完成 ----------
say "== 打包完成 =="
say "安装包目录 ：$OUT_DIR"
say "压缩包     ：$OUT_ZIP"
say "HAP        ：$HAP"
say "版本       ：$VERSION"
say "HAP 大小   ：$HAP_SIZE_BYTES 字节"
say "HAP SHA-256：$HAP_SHA256"
say "签名       ：$SIGN_TYPE（白名单：$SIGN_DEVICE_IDS；有效期至 $SIGN_VALID_UNTIL）"
say "文件       ：$(ls "$OUT_DIR" | tr '\n' ' ')"
