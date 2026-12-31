#!/bin/sh
# infiniLLM推理器 — 一键安装脚本
#
# 用法：
#   sh install.sh                    安装同目录的 entry-default-signed.hap 并启动应用
#   sh install.sh /path/to/xxx.hap   安装指定 HAP（例如重新签名后的包）
#
# 可选环境变量：
#   HDC=/path/to/hdc                 指定 hdc 可执行文件
#   TARGET=<序列号|IP:端口>           连接了多台设备时指定目标设备
#   NO_START=1                       安装后不自动启动应用
#
# 退出码：0 成功；1 失败。

set -u

DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
BUNDLE="com.hm_cannlocal.modelservicemgr"
ABILITY="EntryAbility"
HAP="${1:-${HAP:-$DIR/entry-default-signed.hap}}"
NO_START="${NO_START:-0}"

say() { printf '%s\n' "$*"; }
die() { printf '[错误] %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<'EOF'
用法：
  sh install.sh                   安装同目录的 entry-default-signed.hap 并启动应用
  sh install.sh <hap路径>         安装指定 HAP（例如重新签名后的包）

环境变量：
  HDC=/path/to/hdc                指定 hdc（默认自动查找 PATH 与常见 SDK 路径）
  TARGET=<序列号|IP:端口>          连接多台设备时指定目标设备
  NO_START=1                      只安装，不自动启动
EOF
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
esac

# ---------- 1. 找 hdc ----------
if [ -n "${HDC:-}" ]; then
  if [ -x "$HDC" ]; then
    :
  elif command -v "$HDC" >/dev/null 2>&1; then
    HDC=$(command -v "$HDC")
  else
    die "HDC=$HDC 不可执行，请检查路径。"
  fi
elif command -v hdc >/dev/null 2>&1; then
  HDC=$(command -v hdc)
else
  HDC=""
  for p in \
    "$HOME/Library/Huawei/Sdk/openharmony/"*/toolchains/hdc \
    "$HOME/Library/Huawei/Sdk/"*/openharmony/toolchains/hdc \
    "$HOME/OpenHarmony/Sdk/"*/toolchains/hdc \
    "$HOME/Huawei/Sdk/openharmony/"*/toolchains/hdc \
    "/Applications/DevEco-Studio.app/Contents/sdk/default/openharmony/toolchains/hdc" \
    /data/service/hnp/hmos-clt.org/*/sdk/default/openharmony/toolchains/hdc \
    /data/service/hnp/*/sdk/default/openharmony/toolchains/hdc \
    /opt/openharmony-sdk/*/toolchains/hdc; do
    if [ -x "$p" ]; then HDC="$p"; break; fi
  done
fi
[ -n "${HDC:-}" ] || die "找不到 hdc。请安装 DevEco Studio / HarmonyOS Command Line Tools，或用 HDC=/path/to/hdc 指定。"

# ---------- 2. 找设备 ----------
TARGETS=$("$HDC" list targets 2>/dev/null | tr -d '\r' | grep -v '^\[' | grep -v '^[[:space:]]*$' | cut -f1 | sort -u)
COUNT=$(printf '%s\n' "$TARGETS" | grep -c . 2>/dev/null || true)

get_udid() {
  "$HDC" -t "$1" shell bm get --udid 2>/dev/null | tr -d '\r' | grep -E '^[0-9A-Fa-f-]{16,}$' | head -1
}

if [ -n "${TARGET:-}" ]; then
  say "目标设备（TARGET 指定）：$TARGET"
elif [ "$COUNT" -eq 0 ]; then
  say "未检测到已连接的设备。请检查："
  say "  1. 设备已开启「开发者模式」和「USB 调试」；"
  say "  2. 已用 USB 线连接电脑，并在设备弹窗中点击「允许」；"
  say "  3. 运行 \"$HDC\" list targets 能看到这台设备。"
  exit 1
elif [ "$COUNT" -eq 1 ]; then
  TARGET="$TARGETS"
  say "目标设备：$TARGET"
else
  # 多个连接地址可能指向同一台设备（例如 USB 与网络地址），按 UDID 去重。
  UNIQUE_UDIDS=""
  SAME_UDID=1
  FIRST_TARGET=""
  for t in $TARGETS; do
    [ -n "$FIRST_TARGET" ] || FIRST_TARGET="$t"
    u=$(get_udid "$t")
    if [ -z "$u" ]; then SAME_UDID=0; break; fi
    case " $UNIQUE_UDIDS " in
      *" $u "*) ;;
      *) UNIQUE_UDIDS="$UNIQUE_UDIDS $u" ;;
    esac
  done
  UCOUNT=$(printf '%s\n' $UNIQUE_UDIDS | grep -c . 2>/dev/null || true)
  if [ "$SAME_UDID" -eq 1 ] && [ "${UCOUNT:-0}" -eq 1 ]; then
    TARGET="$FIRST_TARGET"
    SAME_UDID_ID=${UNIQUE_UDIDS# }
    say "检测到多个连接地址，但指向同一台设备（UDID：$SAME_UDID_ID），使用 $TARGET"
  else
    say "检测到多台设备，请用 TARGET 指定其中一台："
    for t in $TARGETS; do
      u=$(get_udid "$t")
      if [ -n "$u" ]; then
        say "  - $t（UDID: $u）"
      else
        say "  - $t"
      fi
    done
    say "示例：TARGET=127.0.0.1:5555 sh install.sh"
    exit 1
  fi
fi

UDID=$(get_udid "$TARGET")
if [ -n "$UDID" ]; then say "设备 UDID：$UDID"; fi

# ---------- 3. 安装 ----------
[ -f "$HAP" ] || die "找不到 HAP 文件：$HAP"
say "HAP：$HAP"
say "正在安装（同包名已安装时会覆盖安装并保留应用数据）…"

OUT=$("$HDC" -t "$TARGET" install -r "$HAP" 2>&1)
RC=$?
printf '%s\n' "$OUT"

if [ "$RC" -ne 0 ] || ! printf '%s' "$OUT" | grep -qi 'success'; then
  say ""
  say "安装失败。常见原因："
  say "  1. 设备的 UDID 不在本安装包的签名 profile 允许范围内（见 README.md「签名与设备白名单」）；"
  say "  2. 设备未开启开发者模式，或未授权 USB 调试；"
  say "  3. 设备不满足要求（HarmonyOS 6.1.0 / API 23 及以上，arm64，2in1/tablet）。"
  exit 1
fi

# ---------- 4. 启动 ----------
if [ "$NO_START" = "1" ]; then
  say "安装完成（NO_START=1，未自动启动）。"
  exit 0
fi

say "启动应用…"
OUT2=$("$HDC" -t "$TARGET" shell aa start -a "$ABILITY" -b "$BUNDLE" 2>&1)
RC2=$?
printf '%s\n' "$OUT2"
if [ "$RC2" -eq 0 ] && printf '%s' "$OUT2" | grep -qi 'success'; then
  say "完成：infiniLLM推理器 已安装并启动。"
else
  say "安装成功，但自动启动失败（可能是屏幕已锁定或设备暂时不可用）。"
  say "可解锁设备后手动执行：\"$HDC\" -t \"$TARGET\" shell aa start -a $ABILITY -b $BUNDLE"
fi
exit 0
