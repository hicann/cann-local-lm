#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# watch.sh — 【单文件】主机一条命令 → N 台（USB 连接的）鸿蒙 PC 自动跑完 gemma-4-E2B-it 出字验收
# watch.sh 实验版：连接两台鸿蒙 PC 时默认拆分用例——设备1跑 TC01–TC03，设备2跑 TC04–TC05。
# 只有一台设备时仍跑全部 5 个用例；--no-split 可关闭分组。
# 容器模式（每个容器绑定一台鸿蒙 PC）：在容器内执行本脚本，用 --cases 指定该容器负责的用例；
#   docker exec <容器1> bash watch.sh --cases TC01,TC02,TC03
#   docker exec <容器2> bash watch.sh --cases TC04,TC05
#
#   bash watch.sh                 # 跑所有已连接设备（host 模式：投递 + UI 点开终端 + 输入命令 + 收结果）
#   bash watch.sh --all --dry-run  # 只做到"打开终端、准备输入"，不执行
#   bash watch.sh --devices S1,S2  # 只跑指定 serial
#   bash watch.sh --all --assign DEV1=TC05 --assign DEV2=TC01,TC02  # 逐设备指定任意用例子集
#   bash watch.sh --all --pc-home /storage/Users/currentUser   # 终端 App（桌面用户）视图的家目录（默认即此路径）
#   bash watch.sh --all --real-home /storage/media/100/local/files/Docs  # hdc shell 视图的家目录（默认自动探测）
#   bash watch.sh --all --launch com.huawei.hmos.hishell EntryAbility     # 直接 aa start 拉起终端（跳过图标识别）
#   bash watch.sh --all --tail                 # 运行时实时打印设备端 device.log 末尾
#   bash watch.sh --all --retries 1            # 单台失败自动重试 1 次（默认 0）
#   bash watch.sh --all --parallel 2           # 两台并行（默认串行）
#   bash watch.sh --all --attach               # 接管模式：设备端已在跑，只等结果收日志（不投递不打字）
#   bash watch.sh --all --attach --allow-finished  # 同时允许读取当前 run_id 的已完成结果
#   bash watch.sh --device ...     # 设备模式（被投递到设备后由 host 触发，人不用手敲）
#
# host 模式做的事（每台设备）：
#   1) 发现设备（hdc list targets）
#   2) 把【本脚本自己】送到设备（--transfer file 默认：hdc file send；备选 b64 分块 / api 设备自拉）
#   3) md5 校验（shell 视图路径）
#   4) 打开终端：优先 aa start（--launch 或内置候选 com.huawei.hmos.hishell/EntryAbility），
#      否则 dumpLayout 识别"终端"图标点击；布局兼容 JSON（新版 uitest）与 XML（旧版）两种格式；
#      终端首启弹"新建会话"框时发 Enter 接受默认
#   5) 令牌以 .git-credentials 经 file send 投递（落盘属主=桌面用户、可读；不经 shell 写入+chmod 600）
#   6) 输入命令：点击终端内容区聚焦（终端是 XComponent，inputText x,y 不生效）→
#      Ctrl+U(keyEvent 2072 2037) 清行 → uitest uiInput text 注入 → Enter(2054)。
#      注意：设备输入法必须处于英文模式，中文输入法会把 ASCII 命令转成乱码！
#   7) 轮询桌面 result.json（shell 视图路径）拿结果（不解析屏幕）→ 拉回日志 → 汇总 runs/<ts>/summary.md
#   8) UI 模式下跑完自动 `aa force-stop` 关闭终端；--keep-terminal 可保留窗口排查
#
# 鸿蒙 PC 路径双视图（本脚本自动适配）：
#   hdc shell（shell 用户）与终端 App（桌面用户）看到的文件系统不同、互不可见：
#     终端视图 /storage/Users/currentUser ↔ shell 视图 /storage/media/100/local/files/Docs
#   shell 侧操作（投递/校验/凭据/轮询/日志回收）自动走 --real-home（可自动探测），
#   打进终端的命令走 --pc-home（用户视图）。
#
# 退出码：0 全部 PASS；1 有设备失败/超时；2 环境问题（无 hdc / 无设备）
set -u

SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
MODE=host
for a in "$@"; do [ "$a" = "--device" ] && MODE=device; done

# ── 共用默认值 ──
# 鸿蒙 PC 是开发主机：脚本、工作区、结果和日志默认都放在桌面用户目录。
# DEVICE_HOME 仅为兼容旧环境变量保留，实际含义与 PC_HOME 相同。
PC_HOME=${PC_HOME:-${DEVICE_HOME:-/storage/Users/currentUser}}
DEVICE_HOME=$PC_HOME
REAL_HOME=${REAL_HOME:-}   # hdc shell 视图的家目录（空=逐台自动探测；双视图设备上与 PC_HOME 不同）
REAL_HOME_EXPLICIT=0
[ -n "$REAL_HOME" ] && REAL_HOME_EXPLICIT=1
OHOS_HOME=${OHOS_HOME:-$PC_HOME/ohos-watch}
REMOTE_SCRIPT=${REMOTE_SCRIPT:-$OHOS_HOME/watch_device.sh}
REMOTE_RESULT=${REMOTE_RESULT:-$OHOS_HOME/result.json}
REMOTE_WS=${REMOTE_WS:-$PC_HOME/projects}
TERMINAL_TEXT=${TERMINAL_TEXT:-终端|Terminal|terminal}
RESULT_TIMEOUT=${RESULT_TIMEOUT:-14400}   # 默认 4h：首次 clone+LFS 权重 10.47GB+拼装远超 40min；可用 --timeout 覆盖
POLL_INTERVAL=${POLL_INTERVAL:-10}
TRANSFER=${TRANSFER:-file}   # file=hdc file send（默认，最省事）｜b64=base64 分块｜api=设备自拉
API_REPO=${API_REPO:-Andyyliu/models_inner}
API_PATH=${API_PATH:-ohos-watch/watch.sh}
API_REF=${API_REF:-main}
TOKEN=${GITCODE_TOKEN:-}
GIT_USER=${GITCODE_USER:-}
# 主机复用容器预配凭据（代码仓不含用户名/令牌）：
#   令牌   ← ~/.git-credentials 密码段（形如 https://oauth2:令牌@gitcode.com）
#   用户名 ← ~/.gitconfig [user] name（真实用户名；.git-credentials 里常是 oauth2 占位，不能当用户名）
if [ -f "$HOME/.git-credentials" ]; then
    [ -n "$TOKEN" ] || TOKEN=$(sed -n "s|.*://[^:]*:\([^@]*\)@gitcode.com.*|\1|p" "$HOME/.git-credentials" 2>/dev/null | head -1)
fi
if [ -z "$GIT_USER" ] && [ -f "$HOME/.gitconfig" ]; then
    GIT_USER=$(awk '/^\[/{s=$0;gsub(/[][]/,"",s);sub(/ .*/,"",s);next} s=="user" && /^[ \t]*name[ \t]*=/{sub(/^[ \t]*name[ \t]*=[ \t]*/,"");print;exit}' "$HOME/.gitconfig" 2>/dev/null)
fi
if [ -z "$GIT_USER" ] && [ -f "$HOME/.git-credentials" ]; then
    u=$(sed -n "s|.*://\([^:]*\):[^@]*@gitcode.com.*|\1|p" "$HOME/.git-credentials" 2>/dev/null | head -1)
    [ -n "$u" ] && [ "$u" != "oauth2" ] && GIT_USER=$u
fi
OUTROOT=${OUTPUT_DIR:-$(cd "$(dirname "$0")" && pwd)/runs}
HDC=${HDC:-hdc}
LAUNCH_BUNDLE=${LAUNCH_BUNDLE:-}
LAUNCH_ABILITY=${LAUNCH_ABILITY:-}
# 图标识别失败时依次 aa start 的终端应用候选（bundle/ability）
KNOWN_TERMINALS=${KNOWN_TERMINALS:-"com.huawei.hmos.hishell/EntryAbility"}
DRY=0
ATTACH=0
ALLOW_FINISHED=0
TAIL=0
KEEP_TERMINAL=0
STRICT_FOCUS=${STRICT_FOCUS:-0}   # 默认保留“坐标缺失时注入当前焦点”的旧行为；=1 时严格失败
RETRIES=0
RETRY_DELAY=10
PARALLEL=1
DEVICES=""
VERIFY=1
DEBUG=${DEBUG:-0}
HOST_CASE_FILTER=""           # 容器模式可显式传入 --cases；非空时优先于自动分组
CUSTOM_CASE_MAP=""            # 可选逐设备映射：--assign DEV1=TC05 --assign DEV2=TC01,TC02
SPLIT_CASES=${SPLIT_CASES:-1}   # watch1 默认：两台设备拆分为 TC01–03 / TC04–05；一台仍跑全部
GROUP_D1=""
GROUP_D2=""

valid_case_filter() { # 空=全部；非空只允许逗号分隔的 TC01..TC05，拒绝空项
    [ -z "$1" ] && return 0
    case "$1" in ,*|*,|*,,*) return 1 ;; esac
    ( IFS=','
      for c in $1; do
          case "$c" in TC01|TC02|TC03|TC04|TC05) ;; *) exit 1 ;; esac
      done )
}

validate_case_map() ( # 校验 --assign 的设备=用例列表格式、重复设备和用例合法性
    [ -z "$CUSTOM_CASE_MAP" ] && exit 0
    IFS='|'; seen=""
    for spec in $CUSTOM_CASE_MAP; do
        [ -z "$spec" ] && continue
        case "$spec" in *=*) ;; *) exit 1 ;; esac
        serial=${spec%%=*}; cases=${spec#*=}
        [ -n "$serial" ] && [ -n "$cases" ] || exit 1
        case " $seen " in *" $serial "*) exit 1 ;; esac
        valid_case_filter "$cases" || exit 1
        seen="$seen $serial"
    done
)

if [ "$MODE" = host ]; then
while [ $# -gt 0 ]; do
    case "$1" in
        --all|-all)              DEVICES=ALL; shift ;;
        --devices|-devices)      DEVICES=${2:?}; shift 2 ;;
        --dry-run|-dry-run)      DRY=1; shift ;;
        --attach|-attach)        ATTACH=1; shift ;;
        --allow-finished)        ALLOW_FINISHED=1; shift ;;
        --no-split|--no-split-cases) SPLIT_CASES=0; shift ;;
        --cases|-cases)          HOST_CASE_FILTER=${2:?}; shift 2 ;;
        --assign|-assign)        CUSTOM_CASE_MAP="$CUSTOM_CASE_MAP|${2:?--assign 需要 设备=用例列表}"; shift 2 ;;
        --transfer|-transfer)    TRANSFER=${2:?}; shift 2 ;;
        --token|-token)          TOKEN=${2:?}; shift 2 ;;
        --git-user|-git-user)    GIT_USER=${2:?}; shift 2 ;;
        --timeout|-timeout)      RESULT_TIMEOUT=${2:?}; shift 2 ;;
        --terminal-text) TERMINAL_TEXT=${2:?}; shift 2 ;;
        --pc-home|--device-home|-device-home) PC_HOME=${2:?}; DEVICE_HOME=$PC_HOME; OHOS_HOME=$PC_HOME/ohos-watch; REMOTE_SCRIPT=$OHOS_HOME/watch_device.sh; REMOTE_RESULT=$OHOS_HOME/result.json; REMOTE_WS=$PC_HOME/projects; shift 2 ;;
        --real-home|-real-home)   REAL_HOME=${2:?}; REAL_HOME_EXPLICIT=1; shift 2 ;;
        --remote-ws|-remote-ws)  REMOTE_WS=${2:?}; shift 2 ;;
        --out|-out)              OUTROOT=${2:?}; shift 2 ;;
        --launch)     LAUNCH_BUNDLE=${2:?}; LAUNCH_ABILITY=${3:?}; shift 3 ;;
        --no-verify|-no-verify)  VERIFY=0; shift ;;
        --debug)                 DEBUG=1; shift ;;
        --tail|-tail)            TAIL=1; shift ;;
        --keep-terminal)         KEEP_TERMINAL=1; shift ;;
        --strict-focus)          STRICT_FOCUS=1; shift ;;
        --retries|-retries)      RETRIES=${2:?}; shift 2 ;;
        --parallel|-parallel)    PARALLEL=${2:?}; shift 2 ;;
        -h|--help|-help)  sed -n '2,35p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        --device)     shift ;;                 # 由上面的 MODE 判定消费
        -*)  printf '  [FAIL] 未知参数: %s（用 --help 查看全部参数）\n' "$1" >&2; exit 2 ;;
        *)   printf '  [FAIL] 不支持的位置参数: %s（用 --help 查看全部参数）\n' "$1" >&2; exit 2 ;;
    esac
done
fi

if [ "$MODE" != device ]; then
    # ─────────────────────── host 模式 ───────────────────────
    set -o pipefail   # dev_shell 的 tr 管道必须保留 hdc 的真实失败状态
    say()  { printf '%s\n' "$*"; }
    info() { printf '    %s\n' "$*"; }
    ok()   { printf '  [ OK ] %s\n' "$*"; }
    warn() { printf '  [WARN] %s\n' "$*"; }
    err()  { printf '  [FAIL] %s\n' "$*"; }

    TS=$(date +%Y%m%d_%H%M%S)
    RUNS=$OUTROOT/$TS
    mkdir -p "$RUNS" || { err "无法创建 $RUNS"; exit 2; }
    command -v "$HDC" >/dev/null 2>&1 || { err "找不到 $HDC（HarmonyOS Command Line Tools）"; exit 2; }
    # Windows Git Bash 下禁止 MSYS 改写鸿蒙 PC 绝对路径；file send 的本地路径则转为 Windows 形式。
    # CRLF 自愈：Windows 编辑器可能把本脚本存成 CRLF，设备 sh 执行带 \r 的脚本会满屏报错。
    # 投递与 md5 校验统一用去 \r 的 LF 副本（SELF_SEND），设备端无需再手工 sed。
    SELF_SEND=$SELF
    if LC_ALL=C grep -q $'\r' "$SELF"; then
        SELF_SEND=$RUNS/.watch_lf.sh
        tr -d '\r' < "$SELF" > "$SELF_SEND"
        warn "watch.sh 是 CRLF 行尾，已自动生成 LF 副本投递（建议编辑器改用 LF 保存）"
    fi
    SELF_NATIVE=$SELF_SEND
    if command -v cygpath >/dev/null 2>&1; then SELF_NATIVE=$(cygpath -w "$SELF_SEND"); fi
    hdc_run() { MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' "$HDC" "$@"; }

    dev_shell() {
        if [ "$DEBUG" -eq 1 ]; then
            # 保留 hdc/设备 stderr 到每台独立文件；默认仍保持原有简洁输出。
            hdc_run -t "$1" shell "$2" 2>>"$RUNS/$1.hdc.stderr.log" | tr -d '\r'
        else
            hdc_run -t "$1" shell "$2" 2>/dev/null | tr -d '\r'
        fi
    }

    device_script_path() { # $1=serial；解析设备脚本绝对路径（file send 不展开变量）
        case "$REMOTE_SCRIPT" in
            /*) printf '%s\n' "$REMOTE_SCRIPT"; return 0 ;;
        esac
        if [ -n "$DEVICE_HOME" ]; then
            case "$DEVICE_HOME" in
                /*) rel=$(printf %s "$REMOTE_SCRIPT" | sed "s|^\$DEVICE_HOME/||;s|^\$HOME/||")
                    printf "%s/%s\n" "$DEVICE_HOME" "$rel"; return 0 ;;
            esac
        fi
        rhome=$(dev_shell "$1" 'printf %s "$HOME"')
        case "$rhome" in
            /*) rel=$(printf '%s' "$REMOTE_SCRIPT" | sed 's|^\$HOME/||')
                printf '%s/%s\n' "$rhome" "$rel" ;;
            *)  return 1 ;;
        esac
    }

    # ── 路径双视图 ──
    # 鸿蒙 PC 上 hdc shell（shell 用户）与终端 App（桌面用户）的挂载命名空间互相隔离：
    #   终端视图 /storage/Users/currentUser ↔ shell 视图 /storage/media/100/local/files/Docs
    # shell 侧操作（投递/校验/轮询/收日志）走真实路径，打进终端的命令走用户视图路径。
    real_path() { # $1=用户视图路径 → stdout shell 视图路径
        case "$1" in
            "$PC_HOME"/*) printf '%s\n' "$REAL_HOME${1#"$PC_HOME"}" ;;
            *)            printf '%s\n' "$1" ;;
        esac
    }
    detect_real_home() { # $1=serial → stdout shell 视图家目录；失败 return 1
        if [ -n "$(dev_shell "$1" "[ -d '$PC_HOME' ] && echo yes")" ]; then
            printf '%s\n' "$PC_HOME"   # 无命名空间隔离（同视图）
            return 0
        fi
        # 已知映射：/storage/Users/currentUser ↔ /storage/media/<uid>/local/files/Docs
        # 用 Desktop/Documents 等"家目录特征"甄别（files 本身不是家目录）
        for uid in 100 101 102; do
            for c in "/storage/media/$uid/local/files/Docs" "/storage/media/$uid/local/Docs"; do
                p=$(dev_shell "$1" "[ -d '$c' ] && { [ -d '$c/Desktop' ] || [ -d '$c/Documents' ] || [ -d '$c/Download' ]; } && echo yes")
                [ "$p" = yes ] && { printf '%s\n' "$c"; return 0; }
            done
        done
        return 1
    }
    setup_real_home() { # $1=serial；逐台探测 REAL_HOME 并设置 R_*（shell 视图路径）变量
        # 多台设备的 shell 视图可能不同；只有用户显式指定 --real-home 时才允许复用。
        if [ "$REAL_HOME_EXPLICIT" -eq 0 ]; then
            REAL_HOME=$(detect_real_home "$1") || { err "$1 探测不到 shell 视图家目录（用 --real-home 指定）"; return 1; }
        elif [ -z "$REAL_HOME" ]; then
            err "$1 --real-home 不能为空"; return 1
        fi
        if [ "$REAL_HOME" = "$PC_HOME" ]; then
            info "shell 与终端同视图: $PC_HOME"
        else
            info "路径双视图: 终端=$PC_HOME  shell=$REAL_HOME"
        fi
        R_OHOS_HOME=$(real_path "$OHOS_HOME")
        R_REMOTE_SCRIPT=$(real_path "$REMOTE_SCRIPT")
        R_REMOTE_RESULT=$(real_path "$REMOTE_RESULT")
        R_REMOTE_WS=$(real_path "$REMOTE_WS")
        return 0
    }

    push_file() { # $1=serial；直接用 hdc file send 把脚本推过去（最省事；目标用 shell 视图路径）
        dst=$(device_script_path "$1") || { err "$1 无法解析设备 HOME"; return 1; }
        rdst=$(real_path "$dst")
        rdir=$(dirname "$rdst")
        probe=$(dev_shell "$1" "mkdir -p $rdir && touch $rdir/.watch_write_test && rm -f $rdir/.watch_write_test && echo ok")
        [ "$probe" = ok ] || { err "鸿蒙 PC 主机目录不可写: $rdir（用 --pc-home 指定桌面终端可访问、--real-home 指定 HDC 可写的目录）"; return 1; }
        hdc_run -t "$1" file send "$SELF_NATIVE" "$rdst" >/dev/null 2>&1 \
            || { err "file send 失败: $SELF_NATIVE → $rdst"; return 1; }
        # file send 落盘属主为桌面用户，shell 可能无权 chmod；sh 执行不要求 x 位，失败可忽略
        dev_shell "$1" "chmod 755 $rdst" >/dev/null
        return 0
    }

    push_b64() { # $1=serial；把本脚本 base64 分块写进设备（不用 hdc file send）
        b64=$(base64 -w0 "$SELF_SEND")
        dev_shell "$1" "mkdir -p $R_OHOS_HOME && rm -f $R_OHOS_HOME/.b64.txt" >/dev/null
        printf '%s' "$b64" | awk '{ for (i = 1; i <= length($0); i += 3000) print substr($0, i, 3000) }' | while IFS= read -r chunk; do
            dev_shell "$1" "printf %s '$chunk' >> $R_OHOS_HOME/.b64.txt" >/dev/null
        done
        dev_shell "$1" "base64 -d $R_OHOS_HOME/.b64.txt > $R_REMOTE_SCRIPT && rm -f $R_OHOS_HOME/.b64.txt"
    }

    push_api() { # $1=serial；设备自拉（需本脚本已在仓里）
        dev_shell "$1" "mkdir -p $R_OHOS_HOME" >/dev/null
        dev_shell "$1" "curl -sS -m 120 -H 'Authorization: Bearer $TOKEN' \
'https://api.gitcode.com/api/v5/repos/$API_REPO/contents/$API_PATH?ref=$API_REF' \
| sed -n 's/.*\"content\":\"\\([^\"]*\\)\".*/\\1/p' | sed 's/\\\\n//g' | base64 -d > $R_REMOTE_SCRIPT"
    }

    verify_md5() { # $1=serial
        [ "$VERIFY" -eq 1 ] || return 0
        want=$(md5sum "$SELF_SEND" | awk '{print $1}')
        dst=$(device_script_path "$1") || { err "$1 无法解析设备脚本路径"; return 1; }
        rdst=$(real_path "$dst")
        got=$(dev_shell "$1" "md5sum $rdst 2>/dev/null | cut -d' ' -f1" | awk '{print $1}' | tail -1)
        [ "$want" = "$got" ] && { ok "脚本 md5 一致（$want）"; return 0; }
        err "md5 不一致（want=$want got=${got:-none}，设备文件=$rdst）"; return 1
    }

    ui_dump() { # $1=serial $2=本地文件
        # dumpLayout 的落盘路径必须对 uitest 进程可写：双视图设备上用户数据目录（R_OHOS_HOME）
        # 会被 SELinux 拒绝（shell 自己 touch 得到，但 uitest 进程写不进），故固定用 /data/local/tmp。
        # 成功时输出含 "DumpLayout saved to:"；失败时 cat 会把错误信息当内容，须一并防住。
        out=$(dev_shell "$1" "uitest dumpLayout -p /data/local/tmp/.watch_ui.xml")
        case "$out" in *saved*) ;; *) return 1 ;; esac
        dev_shell "$1" "cat /data/local/tmp/.watch_ui.xml" > "$2"
        [ -s "$2" ] && ! grep -q 'No such file' "$2"
    }

    ui_find_center() { # $1=布局文件 $2=文本正则 → "cx cy"
        # 新版 uitest dumpLayout 输出 JSON（"text":"..."、"bounds":"[x,y][x,y]"），
        # 旧版输出 XML（text="..."、bounds="[x,y][x,y]"）。两种格式都解析。
        awk -v pat="$2" '
            { s=$0
              gsub(/<node/, "\n<node", s); gsub(/\{"attributes"/, "\n@node", s)
              n=split(s, nodes, "\n")
              for (i=1;i<=n;i++) { line=nodes[i]
                if (line !~ /bounds/) continue
                hit=0
                if (match(line, /text="[^"]*"/)) { t=substr(line,RSTART+6,RLENGTH-7); if (t ~ pat) hit=1 }
                if (!hit && match(line, /"text":"[^"]*"/)) { t=substr(line,RSTART+8,RLENGTH-9); if (t ~ pat) hit=1 }
                if (!hit && match(line, /content-desc="[^"]*"/)) { t=substr(line,RSTART+14,RLENGTH-15); if (t ~ pat) hit=1 }
                if (!hit && match(line, /"description":"[^"]*"/)) { t=substr(line,RSTART+15,RLENGTH-16); if (t ~ pat) hit=1 }
                if (!hit) continue
                if (match(line, /\[[0-9-]+,[0-9-]+\]\[[0-9-]+,[0-9-]+\]/)) {
                  b=substr(line,RSTART,RLENGTH); split(b,p,"]")
                  split(substr(p[1],2),a1,","); split(substr(p[2],2),a2,",")
                  printf "%d %d\n",(a1[1]+a2[1])/2,(a1[2]+a2[2])/2; exit
                } } }' "$1" | head -1
    }

    ui_capable() { # $1=serial → yes|no（设备上有没有 uitest）
        r=$(dev_shell "$1" "command -v uitest >/dev/null 2>&1 && echo yes || echo no")
        [ "$r" = "yes" ] && echo yes || echo no
    }

    term_window_center() { # $1=serial $2=bundle(可空) → stdout "cx cy"（终端窗口中心）
        jf=$RUNS/.term-$1.json
        ui_dump "$1" "$jf" || return 1
        # 已知 bundle：优先取该应用的窗口节点——点击其中心必然落在终端窗口内并带到前台。
        # bundle 未知（纯图标路径）：退而取"聚焦的 XComponent"（终端渲染面；其它应用也可能
        # 有聚焦的 XComponent，所以 host 侧总是先 aa start 把终端带到前台再取坐标）。
        awk -v b="$2" '
            { s=$0; gsub(/<node/, "\n<node", s); gsub(/\{"attributes"/, "\n@node", s)
              n=split(s, nodes, "\n")
              for (i=1;i<=n;i++) { line=nodes[i]
                if (line !~ /bounds/) continue
                if (!match(line, /\[[0-9-]+,[0-9-]+\]\[[0-9-]+,[0-9-]+\]/)) continue
                bnd=substr(line,RSTART,RLENGTH)
                isx=(line ~ /"type":"XComponent"/) || (line ~ /type="XComponent"/)
                isf=(line ~ /"focused":"true"/) || (line ~ /focused="true"/)
                isb=(b != "" && (index(line, "\"bundleName\":\"" b "\"") > 0 || index(line, "bundleName=\"" b "\"") > 0))
                if ((b != "" && isb) || (b == "" && isx && isf)) {
                  split(bnd,p,"]")
                  split(substr(p[1],2),a1,","); split(substr(p[2],2),a2,",")
                  printf "%d %d\n",(a1[1]+a2[1])/2,(a1[2]+a2[2])/2
                  exit
                } } }' "$jf"
    }

    open_terminal() { # $1=serial → stdout "cx cy"（终端窗口中心，供打字聚焦）
        # 返回值语义：
        #   1 = 终端未拉起；--strict-focus 下坐标不可信也失败
        #   0 = 终端已拉起；默认保留坐标缺失时注入当前焦点的旧行为
        # 不能优先走"桌面图标识别"：正则 终端|Terminal|terminal 可能匹配到其它窗口里的文字
        # （如浏览器页面内容），点错应用后命令会打进别的窗口（实测踩坑）。
        launched=0
        if [ -n "$LAUNCH_BUNDLE" ] && [ -n "$LAUNCH_ABILITY" ]; then
            out=$(dev_shell "$1" "aa start -a $LAUNCH_ABILITY -b $LAUNCH_BUNDLE")
            case "$out" in *uccess*) launched=1 ;; esac
        else
            for t in $KNOWN_TERMINALS; do
                tb=${t%/*}; ta=${t#*/}
                out=$(dev_shell "$1" "aa start -a $ta -b $tb")
                case "$out" in *uccess*) LAUNCH_BUNDLE=$tb; LAUNCH_ABILITY=$ta; launched=1; break ;; esac
            done
        fi
        if [ "$launched" -eq 0 ]; then
            # 优先级 2（兜底）：dumpLayout 识别桌面"终端"图标并点击
            xml=$RUNS/.ui-$1.xml
            for i in 1 2 3 4 5 6 7 8 9 10; do
                if ui_dump "$1" "$xml"; then
                    ipos=$(ui_find_center "$xml" "$TERMINAL_TEXT")
                    [ -n "$ipos" ] && { dev_shell "$1" "uitest uiInput click $ipos" >/dev/null; launched=1; break; }
                fi
                sleep 2
            done
        fi
        [ "$launched" -eq 1 ] || return 1
        sleep 3
        # 终端首启可能弹"新建会话"框（XComponent 渲染、无障碍树不可见）：先清残留再 Enter 接受默认按钮；
        # 已有活动会话时也只是清空输入后回车，不会误执行残留命令。
        dev_shell "$1" "uitest uiInput keyEvent 2072 2037" >/dev/null
        sleep 1
        dev_shell "$1" "uitest uiInput keyEvent 2054" >/dev/null
        sleep 2
        pos=$(term_window_center "$1" "$LAUNCH_BUNDLE")
        if [ -z "$pos" ]; then
            # 坐标没定位到：再拉一次已知终端并重新定位；仍取不到则安全失败
            for t in $KNOWN_TERMINALS; do
                tb=${t%/*}; ta=${t#*/}
                out=$(dev_shell "$1" "aa start -a $ta -b $tb")
                case "$out" in *uccess*) LAUNCH_BUNDLE=$tb; break ;; esac
            done
            sleep 3
            pos=$(term_window_center "$1" "$LAUNCH_BUNDLE")
        fi
        if [ -z "$pos" ] && [ "$STRICT_FOCUS" -eq 1 ]; then
            return 1   # 可选严格模式：坐标不确定就不输入
        fi
        # 默认保持原有行为：aa start 已把终端带到前台时，即使坐标暂时缺失也允许注入当前焦点。
        printf '%s\n' "${LAUNCH_BUNDLE:-com.huawei.hmos.hishell}" > "$RUNS/$1.terminal_bundle"
        echo "$pos"
        return 0
    }

    write_cred_to_device() { # $1=serial；令牌走 file send 投递 .git-credentials
        # 不再用 shell 写入 + chmod 600：双视图设备上路径不对，且文件属主/权限会导致桌面用户读不到；
        # file send 落盘属主=桌面用户、组可读，设备侧脚本可直接解析。命令行与打字内容中不出现令牌。
        if [ -z "${TOKEN:-}" ]; then
            warn "未给 --token，设备将依赖它自己已有的 ~/.git-credentials"
            return 0
        fi
        rcred=$(real_path "$DEVICE_HOME/.git-credentials")
        ctmp=$RUNS/.git-credentials.$1
        printf 'https://%s:%s@gitcode.com\n' "$GIT_USER" "$TOKEN" > "$ctmp" || return 1
        chmod 600 "$ctmp" 2>/dev/null || true   # 临时凭据只允许当前 host 用户读写
        # 本地路径必须转 Windows 形式：MSYS2_ARG_CONV_EXCL='*' 下 hdc 会把 /d/... 当相对路径，
        # file send 静默失败 → 设备没有 .git-credentials → 设备侧报"缺少令牌"
        ctmp_native=$ctmp
        command -v cygpath >/dev/null 2>&1 && ctmp_native=$(cygpath -w "$ctmp")
        if hdc_run -t "$1" file send "$ctmp_native" "$rcred" >/dev/null 2>&1; then
            rm -f "$ctmp"
            present=$(dev_shell "$1" "[ -s '$rcred' ] && echo present")
            [ "$present" = present ] || { err "$1 凭据文件未真正落盘（$rcred）"; return 1; }
            ok "凭据已投递（file send）"
        else
            rm -f "$ctmp"; err "$1 投递 .git-credentials 失败（$rcred）"; return 1
        fi
    }

    clear_remote_result() { # $1=serial；删除失败必须中止，否则会误读上一轮 PASS
        r=$(dev_shell "$1" "rm -f $R_REMOTE_RESULT; [ ! -e $R_REMOTE_RESULT ] && echo cleared")
        [ "$r" = cleared ] || { err "$1 无法清除旧结果文件 $R_REMOTE_RESULT"; return 1; }
    }

    type_command() { # $1=serial $2=命令 $3=终端内容区中心坐标（可空）
        # 终端是 XComponent 原生渲染：inputText x,y 不生效。流程：
        # 点击内容区聚焦 → Ctrl+U(2072+2037) 清残留 → uiInput text 注入（打给已聚焦组件）→ Enter(2054)。
        # 实测：hdc shell 会拆碎双引号包裹的多词文本（引号错位/只注入第一个词），
        # text 参数必须用单引号包裹；命令内的单引号按 '\'' 转义。
        if [ -n "${3:-}" ]; then
            dev_shell "$1" "uitest uiInput click $3" >/dev/null
            sleep 1
        fi
        dev_shell "$1" "uitest uiInput keyEvent 2072 2037" >/dev/null
        sleep 1
        esc=$(printf '%s' "$2" | sed "s/'/'\\\\''/g")
        dev_shell "$1" "uitest uiInput text '$esc'" >/dev/null
        sleep 1
        dev_shell "$1" "uitest uiInput keyEvent 2054" >/dev/null
    }

    # ─────────────────────── 鸿蒙 XPM 安全开关自动开启（best-effort）───────────────────────
    # 设备端 ensure_git 报 EXEC_BLOCKED = 「运行来自非应用市场的扩展程序」开关未开，内核 XPM
    # 拦截一切非应用市场二进制（git、bbit 引擎都跑不了）。这里用 UI 自动化把开关打开：
    #   唤醒屏幕 → 聚焦设置 → 隐私和安全 > 高级 > 运行来自非应用市场的扩展程序 > 确定
    # 需主机有 python3 解析无障碍树；无 python3 或自动化失败 → 回退清晰人工指引（不静默卡住）。
    write_ui_action_py() {
        cat > "$RUNS/.ui_action.py" <<'PYEOF'
import json, sys
def nodes(n):
    yield n.get('attributes', {})
    for c in n.get('children', []) or []:
        yield from nodes(c)
def center(b):
    try:
        p = b.replace('][', ',').strip('[]').split(',')
        x1, y1, x2, y2 = map(int, p)
        return (x1 + x2) // 2, (y1 + y2) // 2
    except Exception:
        return None
def load(path):
    try:
        txt = open(path, encoding='utf-8').read().strip()
        return json.loads(txt) if txt else None
    except Exception:
        return None
def main():
    mode, path = sys.argv[1], sys.argv[2]
    data = load(path)
    if data is None:
        sys.exit(1)
    ns = list(nodes(data))
    if mode == 'toggle':
        for a in ns:
            if a.get('type') == 'Toggle' and a.get('id') == 'toggle':
                c = center(a.get('bounds', ''))
                if c:
                    print(f"{a.get('checked','false')} {c[0]} {c[1]}", end=''); return
        sys.exit(1)
    if mode == 'confirm':
        for a in ns:
            if a.get('text') == '确定' and a.get('clickable') == 'true':
                c = center(a.get('bounds', ''))
                if c:
                    print(f'{c[0]} {c[1]}', end=''); return
        sys.exit(1)
    if mode == 'findid':
        want = sys.argv[3]
        for a in ns:
            if a.get('id') == want:
                c = center(a.get('bounds', ''))
                if c:
                    print(f'{c[0]} {c[1]}', end=''); return
        sys.exit(1)
    if mode == 'goset':
        cands = [center(a.get('bounds','')) for a in ns if a.get('text')=='去设置' and a.get('clickable')=='true']
        cands = [c for c in cands if c]
        if not cands: sys.exit(1)
        c = max(cands, key=lambda t: t[1])
        print(f'{c[0]} {c[1]}', end='')
if __name__ == '__main__':
    main()
PYEOF
    }

    enable_nonmarket_switch() { # $1=serial → 0=开关已确认为开
        s=$1
        command -v python3 >/dev/null 2>&1 || { warn "主机无 python3，无法自动开启安全开关"; return 1; }
        [ -f "$RUNS/.ui_action.py" ] || write_ui_action_py
        uj=$RUNS/$s.remed-ui.json; best=$RUNS/$s.remed-best.json
        rgrab() { dev_shell "$s" "power-shell wakeup" >/dev/null
                  dev_shell "$s" "uitest dumpLayout -p /data/local/tmp/.remed_ui.xml" >/dev/null
                  dev_shell "$s" "cat /data/local/tmp/.remed_ui.xml" > "$uj"; }
        rclick() { dev_shell "$s" "uitest uiInput click $1 $2" >/dev/null; sleep 1; }
        # 唤醒屏幕并解锁（屏幕休眠时 dumpLayout 返回空，必须先唤醒）
        dev_shell "$s" "power-shell wakeup" >/dev/null
        dev_shell "$s" "uitest uiInput keyEvent 2054" >/dev/null
        dev_shell "$s" "uitest uiInput swipe 1560 1800 1560 800 300" >/dev/null
        sleep 1
        dev_shell "$s" "aa start -U privacy_settings" >/dev/null; sleep 4
        dev_shell "$s" "uitest uiInput click 1560 977" >/dev/null; sleep 2
        # 等设置页渲染完成（取多帧最大者，检测左侧菜单稳定 id）
        ready=0; bsz=0
        for k in 1 2 3 4 5 6 7 8 9 10 11 12; do
            rgrab
            sz=$(wc -c < "$uj" 2>/dev/null | tr -d ' '); sz=${sz:-0}
            if [ "$sz" -gt "$bsz" ]; then bsz=$sz; cp -f "$uj" "$best" 2>/dev/null; fi
            if [ -n "$(python3 "$RUNS/.ui_action.py" findid "$best" privacy_settings.title 2>/dev/null)" ]; then
                ready=1; cp -f "$best" "$uj"; break
            fi
            sleep 1
        done
        [ "$ready" -eq 1 ] || { warn "设置页未能渲染，自动开启放弃"; return 1; }
        # 若已在高级页（toggle 存在）直接用；否则滚动找「高级」入口
        t=$(python3 "$RUNS/.ui_action.py" toggle "$uj" 2>/dev/null)
        if [ -z "$t" ]; then
            adv=""
            for k in 1 2 3 4 5 6 7 8 9 10 11 12; do
                adv=$(python3 "$RUNS/.ui_action.py" findid "$uj" auto_menu_adv_title 2>/dev/null)
                [ -n "$adv" ] && break
                dev_shell "$s" "uitest uiInput swipe 1800 1400 1800 500 500" >/dev/null; sleep 1
                rgrab
            done
            [ -n "$adv" ] || { warn "找不到「高级」入口，自动开启放弃"; return 1; }
            rclick $adv; sleep 3; rgrab
            t=$(python3 "$RUNS/.ui_action.py" toggle "$uj" 2>/dev/null)
        fi
        ck=$(printf '%s' "$t" | awk '{print $1}'); cx=$(printf '%s' "$t" | awk '{print $2}'); cy=$(printf '%s' "$t" | awk '{print $3}')
        [ -n "$ck" ] || { warn "高级页未找到开关，自动开启放弃"; return 1; }
        if [ "$ck" != "true" ]; then
            rclick $cx $cy; sleep 2; rgrab
            cf=$(python3 "$RUNS/.ui_action.py" confirm "$uj" 2>/dev/null)
            [ -n "$cf" ] && { rclick $cf; sleep 2; }
        fi
        rgrab
        t=$(python3 "$RUNS/.ui_action.py" toggle "$uj" 2>/dev/null)
        case "$t" in true*) ok "安全开关「运行来自非应用市场的扩展程序」已开启"; return 0 ;;
                    *) warn "开关状态未确认为开（$t）"; return 1 ;; esac
    }

    close_terminal() { # $1=serial；结果已写文件后再关闭终端，清理动作不影响测试结果
        [ "$KEEP_TERMINAL" -eq 0 ] || return 0
        b=${LAUNCH_BUNDLE:-com.huawei.hmos.hishell}
        bf=$RUNS/$1.terminal_bundle
        [ -f "$bf" ] && b=$(cat "$bf")   # open_terminal 在命令替换子 shell 中运行，实际 bundle 通过文件回传
        if dev_shell "$1" "aa force-stop $b" >/dev/null 2>&1; then
            ok "$1 已关闭终端（$b）"
        else
            warn "$1 终端关闭失败（$b），不影响本次测试结果"
        fi
    }

    result_json_valid() { # 优先用 python/node 做完整 JSON 解析，没有则做严格结构检查
        f=$1
        if command -v python3 >/dev/null 2>&1; then
            python3 - "$f" <<'PY'
import json, sys
with open(sys.argv[1], encoding='utf-8') as f:
    obj = json.load(f)
assert isinstance(obj, dict) and isinstance(obj.get('cases'), list)
PY
            return $?
        fi
        if command -v node >/dev/null 2>&1; then
            node -e 'const fs=require("fs"); const o=JSON.parse(fs.readFileSync(process.argv[1],"utf8")); if(!o || !Array.isArray(o.cases)) process.exit(1)' "$f"
            return $?
        fi
        grep -q '^{' "$f" && grep -q '}$' "$f" && grep -q '"ts":"' "$f" && grep -q '"log":"' "$f" && grep -q '"cases":\[' "$f"
    }

    validate_result_cases() { # $1=结果文件 $2=期望用例列表；每个期望 ID 恰好一次，且没有额外 ID
        awk -v expected="$2" '
          BEGIN { n=split(expected, a, ","); for (i=1;i<=n;i++) want[a[i]]=1 }
          { rest=$0
            while (match(rest, /"id":"TC0[1-5]"/)) {
              id=substr(rest, RSTART+6, RLENGTH-7); rest=substr(rest, RSTART+RLENGTH)
              if (!(id in want)) bad=1
              seen[id]++
            } }
          END { for (id in want) if (seen[id] != 1) bad=1; if (bad) exit 1 }' "$1"
    }

    wait_result() { # $1=serial $2=本地文件 $3=期望 run_id $4=期望 selected_cases
        waited=0; live_grace=${LIVE_GRACE:-180}; alive=0
        while [ "$waited" -lt "$RESULT_TIMEOUT" ]; do
            out=$(dev_shell "$1" "cat $R_REMOTE_RESULT 2>/dev/null")
            if [ -n "$out" ]; then
                got_run=$(printf '%s' "$out" | sed -n 's/.*"run_id":"\([^"]*\)".*/\1/p')
                got_cases=$(printf '%s' "$out" | sed -n 's/.*"selected_cases":"\([^"]*\)".*/\1/p')
                if [ "$got_run" = "$3" ] && [ "$got_cases" != "$4" ]; then
                    err "$1 结果用例组不匹配（实际 ${got_cases:-空}，期望 $4）"; return 2
                fi
                if [ "$got_run" = "$3" ] && [ "$got_cases" = "$4" ]; then
                    printf '%s\n' "$out" > "$2"
                    if ! result_json_valid "$2" || ! validate_result_cases "$2" "$4"; then
                        err "$1 结果 JSON 不完整或缺少分配的用例"; return 2
                    fi
                    return 0
                fi
            fi
            if [ "$ATTACH" -eq 0 ] && [ "$alive" -eq 0 ]; then
                # 设备 main 一开始写 current_run_id；首次运行/空工作区也能检测，不依赖目录快照。
                rid=$(dev_shell "$1" "cat $R_OHOS_HOME/current_run_id 2>/dev/null")
                if [ "$rid" = "$3" ]; then
                    alive=1
                elif [ "$waited" -ge "$live_grace" ]; then
                    err "打字后 ${live_grace}s 设备端无本次 run_id（命令未进终端/输入法或焦点异常）"
                    return 2
                fi
            fi
            if [ "$TAIL" -eq 1 ]; then
                t=$(dev_shell "$1" "tail -n 3 $R_OHOS_HOME/device.log 2>/dev/null")
                [ -n "$t" ] && printf '%s\n' "$t" | sed 's/^/    [设备日志] /'
            fi
            sleep "$POLL_INTERVAL"; waited=$((waited + POLL_INTERVAL)); printf '.'
        done
        return 1
    }

    assigned_cases() { # $1=serial → 这台设备负责的用例；空=全部
        if [ -n "$CUSTOM_CASE_MAP" ]; then
            printf '%s\n' "$CUSTOM_CASE_MAP" | tr '|' '\n' | while IFS= read -r spec; do
                case "$spec" in
                    "$1"=*) printf '%s\n' "${spec#*=}"; break ;;
                esac
            done
            return 0
        fi
        [ "$SPLIT_CASES" -eq 1 ] || return 0
        case "$1" in
            "$GROUP_D1") printf 'TC01,TC02,TC03\n' ;;
            "$GROUP_D2") printf 'TC04,TC05\n' ;;
        esac
    }

    pull_device_state() { # $1=serial $2=设备输出目录；超时/打字失败也保留现场
        s=$1; dst=$2/device-state.log
        native=$dst
        command -v cygpath >/dev/null 2>&1 && native=$(cygpath -w "$dst")
        if hdc_run -t "$s" file recv "$R_OHOS_HOME/device.log" "$native" >/dev/null 2>&1 && [ -f "$dst" ]; then
            ok "$s 已回收超时/失败现场: $dst"
        else
            warn "$s 未能回收 device.log（$R_OHOS_HOME/device.log）"
        fi
    }

    run_one() { # $1=serial
        s=$1; ddir=$RUNS/$s; mkdir -p "$ddir"
        terminal_opened=0
        say ""; say "===== 设备 $s ====="
        setup_real_home "$s" || { echo FAIL > "$ddir/state"; return 1; }
        cases=$(assigned_cases "$s")
        # 每个容器对应一台鸿蒙 PC 时，由容器外/Ci 显式传 --cases；此时优先于设备顺序分组。
        if [ -n "$HOST_CASE_FILTER" ]; then cases=$HOST_CASE_FILTER; fi
        case_arg=""
        if [ -n "$cases" ]; then
            case_arg=" --cases $cases"
            info "分配用例: $cases"
        fi
        printf '%s\n' "${cases:-TC01,TC02,TC03,TC04,TC05}" > "$ddir/cases"
        expected_cases=${cases:-TC01,TC02,TC03,TC04,TC05}
        if [ "$ATTACH" -eq 1 ]; then
            # 接管模式：读取设备当前 run_id，只接受同一轮、同一组用例的结果。
            info "attach 模式：跳过投递/终端，直接等设备端结果"
            expected_run_id=$(dev_shell "$s" "cat $R_OHOS_HOME/current_run_id 2>/dev/null")
            [ -n "$expected_run_id" ] || { err "$s 找不到 current_run_id，无法安全接管（旧脚本不支持）"; echo FAIL > "$ddir/state"; return 1; }
            pid=$(dev_shell "$s" "cat $R_OHOS_HOME/device.pid 2>/dev/null")
            if [ "$ALLOW_FINISHED" -eq 0 ]; then
                active=$(dev_shell "$s" "[ -n '$pid' ] && kill -0 $pid 2>/dev/null && echo active")
                [ "$active" = active ] || { err "$s 没有活动测试进程，attach 拒绝把上一轮结果当本轮（确需收集已完成结果请加 --allow-finished）"; echo FAIL > "$ddir/state"; return 1; }
            else
                info "允许读取已完成的当前 run_id 结果（--allow-finished）"
            fi
        else
        watch_run_id="$TS-$s-$(date +%s)"
        expected_run_id=$watch_run_id
        info "1) 投递脚本（$TRANSFER）"
        case "$TRANSFER" in
            file) push_file "$s" || { echo FAIL > "$ddir/state"; return 1; } ;;
            b64) push_b64 "$s" ;;
            api) push_api "$s" ;;
            *)   err "未知 --transfer: $TRANSFER"; echo FAIL > "$ddir/state"; return 1 ;;
        esac
        if ! verify_md5 "$s"; then
            if [ "$TRANSFER" = file ]; then
                warn "$s 校验失败，重新投递一次后再校验"
                push_file "$s" || { echo FAIL > "$ddir/state"; return 1; }
                verify_md5 "$s" || { echo FAIL > "$ddir/state"; return 1; }
            else
                echo FAIL > "$ddir/state"; return 1
            fi
        fi
        write_cred_to_device "$s" || { echo FAIL > "$ddir/state"; return 1; }   # 凭据投递失败立即失败，不让设备空跑
        # 打字前生成唯一 run_id；设备结果必须带同一个 id 才会被接受。
        if [ "$PC_HOME" = "/storage/Users/currentUser" ] &&
            [ "$REMOTE_SCRIPT" = "$PC_HOME/ohos-watch/watch_device.sh" ] &&
            [ "$REMOTE_RESULT" = "$PC_HOME/ohos-watch/result.json" ] &&
            [ "$REMOTE_WS" = "$PC_HOME/projects" ]; then
            # 默认新机复用终端已有的 HOME 和设备侧默认参数，尽量缩短 UI 注入文本，降低丢字符/串字概率。
            cmd="export OHOS_HOME=$OHOS_HOME; WATCH_RUN_ID=$watch_run_id sh $REMOTE_SCRIPT --device$case_arg"
        else
            cmd="export HOME=$PC_HOME; export OHOS_HOME=$OHOS_HOME; export RESULT_FILE=$REMOTE_RESULT; WATCH_RUN_ID=$watch_run_id sh $REMOTE_SCRIPT --device --workspace $REMOTE_WS$case_arg"
        fi
        # UI 模式也必须落设备日志，host --tail 才有内容可读；结果文件仍由设备脚本单独原子写入。
        cmd="$cmd > $OHOS_HOME/device.log 2>&1"
        if [ "$(ui_capable "$s")" = "yes" ]; then
            info "2) 打开终端（uitest 可用）"
            pos=$(open_terminal "$s") || { err "$s 打不开终端"; echo FAIL > "$ddir/state"; return 1; }
            terminal_opened=1
            ok "终端已打开（${pos:-已聚焦}）"
            info "3) 输入命令"
            if [ "$DRY" -eq 1 ]; then ok "dry-run：将输入 [$cmd]"; echo DRY > "$ddir/state"; return 0; fi
            clear_remote_result "$s" || { close_terminal "$s"; echo FAIL > "$ddir/state"; return 1; }
            dev_shell "$s" ": > $R_OHOS_HOME/device.log" >/dev/null
            type_command "$s" "$cmd" "$pos"; ok "已输入：$cmd"
        else
            warn "该设备没有 uitest，回退为 shell 直接执行（等价于在终端里敲这条命令）"
            info "2) 启动执行"
            if [ "$DRY" -eq 1 ]; then ok "dry-run：将执行 [$cmd]"; echo DRY > "$ddir/state"; return 0; fi
            clear_remote_result "$s" || { echo FAIL > "$ddir/state"; return 1; }
            dev_shell "$s" "mkdir -p $R_OHOS_HOME; export HOME=$REAL_HOME; export OHOS_HOME=$R_OHOS_HOME; export RESULT_FILE=$R_REMOTE_RESULT; export WATCH_RUN_ID=$watch_run_id; nohup sh $R_REMOTE_SCRIPT --device --workspace $R_REMOTE_WS$case_arg > $R_OHOS_HOME/device.log 2>&1 &" >/dev/null
            ok "已在设备后台启动（日志：$R_OHOS_HOME/device.log）"
        fi
        fi
        info "4) 等结果（≤${RESULT_TIMEOUT}s）"
        wr=0
        wait_result "$s" "$ddir/result.json" "$expected_run_id" "$expected_cases" || wr=$?
        # 结果已落到 host；成功、失败、TEXTFAIL/超时都清理终端。shell 降级模式没开窗口，不调用。
        if [ "$terminal_opened" -eq 1 ]; then close_terminal "$s"; fi
        if [ "$wr" -eq 0 ]; then
            # 有文件不等于成功：必须核对设备侧 rc/fail，且失败也要拉回现场日志。
            jrc=$(sed -n 's/.*"rc":\([0-9][0-9]*\).*/\1/p' "$ddir/result.json" | head -1)
            jpass=$(sed -n 's/.*"pass":\([0-9][0-9]*\).*/\1/p' "$ddir/result.json" | head -1)
            jfail=$(sed -n 's/.*"fail":\([0-9][0-9]*\).*/\1/p' "$ddir/result.json" | head -1)
            jreason=$(sed -n 's/.*"reason":"\([^"]*\)".*/\1/p' "$ddir/result.json" | head -1)
            actual_pass=$(grep -o '"result":"PASS"' "$ddir/result.json" 2>/dev/null | wc -l | tr -d ' ')
            actual_fail=$(grep -o '"result":"FAIL"' "$ddir/result.json" 2>/dev/null | wc -l | tr -d ' ')
            if [ "$actual_pass" != "${jpass:-}" ] || [ "$actual_fail" != "${jfail:-}" ]; then
                err "$s 结果计数不一致（pass=${jpass:-?}/${actual_pass} fail=${jfail:-?}/${actual_fail}）"
                echo FAIL > "$ddir/state"; return 1
            fi
            rlog=$(sed -n 's/.*"log":"\([^"]*\)".*/\1/p' "$ddir/result.json" | head -1)
            if [ -n "$rlog" ]; then
                rm -rf "$ddir/logs"
                rlog_real=$(real_path "$rlog")   # result.json 里的 log 是用户视图路径，file recv 需 shell 视图
                # 本地目标须转 Windows 形式（同 SELF_NATIVE 的处理）：MSYS_NO_PATHCONV 下 hdc 会把
                # /e/... 当相对路径，建目录失败——且失败时 hdc 仍返回退出码 0，必须校验产物真实存在
                recv_dst_native=$ddir/logs
                command -v cygpath >/dev/null 2>&1 && recv_dst_native=$(cygpath -w "$ddir/logs")
                if hdc_run -t "$s" file recv "$rlog_real" "$recv_dst_native" >/dev/null 2>&1 && [ -d "$ddir/logs" ]; then
                    rbase=$(basename "$rlog_real")   # Windows 的 file recv 会在目标里多套一层远端目录名，拍平
                    if [ -d "$ddir/logs/$rbase" ]; then
                        mv -f "$ddir/logs/$rbase"/* "$ddir/logs/" 2>/dev/null
                        rmdir "$ddir/logs/$rbase" 2>/dev/null
                    fi
                    ok "设备日志已拉回: $ddir/logs"
                else
                    warn "拉取设备日志失败（$rlog_real），仅保留 result.json"
                fi
            fi
            if [ "${jrc:-1}" -eq 0 ] && [ "${jfail:-1}" -eq 0 ] && [ "${jpass:-0}" -gt 0 ]; then
                ok "收到: $(cat "$ddir/result.json")"; echo DONE > "$ddir/state"
            else
                err "$s 设备返回失败（rc=${jrc:-?} PASS=${jpass:-0} FAIL=${jfail:-?}）${jreason:+：$jreason}"
                echo FAIL > "$ddir/state"; return 1
            fi
        else
            if [ "$wr" -eq 2 ]; then
                echo TEXTFAIL > "$ddir/state"   # 打字未生效，wait_result 已打印原因
            else
                err "$s 超时"; echo TIMEOUT > "$ddir/state"
            fi
            pull_device_state "$s" "$ddir"
            return 1
        fi
    }

    # 不指定 --all / --devices 时默认等于 --all（看护的人只敲一条命令即可）
    [ -z "$DEVICES" ] && DEVICES=ALL
    if [ "$DEVICES" = "ALL" ]; then
        RAW=$(hdc_run list targets 2>&1 | tr -d '\r')
        DEVICES=$(printf '%s\n' "$RAW" | grep -vE "^[[:space:]]*$|\[Empty\]|unknown" | awk '{print $1}' | tr '\n' ',' | sed 's/,$//')
        if [ -z "$DEVICES" ]; then
            err "没有发现任何设备。hdc list targets 原始输出："
            printf '%s\n' "$RAW" | sed 's/^/      | /'
            cat <<'HINT'
    排查顺序：
      1) 设备是否已开「开发者模式 → USB 调试」，并在弹窗里点过「允许」；
      2) 换一根数据线/换一个 USB 口（有的线只能充电）；
      3) 重启 hdc 服务：hdc kill && hdc start，再 hdc list targets；
      4) 确认 hdc 版本与设备系统匹配（hdc -v）；
      5) 若输出里有 serial 但带 unauthorized/offline，需要先在设备上授权。
HINT
            exit 2
        fi
    fi
    [ -n "$DEVICES" ] || { err "没有指定设备"; exit 2; }
    dup=$(printf '%s\n' $(printf '%s' "$DEVICES" | tr ',' ' ') | awk 'seen[$0]++ {print; exit}')
    [ -z "$dup" ] || { err "设备列表存在重复 serial: $dup（同一台设备不能同时承担两组任务）"; exit 2; }
    if ! valid_case_filter "$HOST_CASE_FILTER"; then
        err "非法 --cases: $HOST_CASE_FILTER（只允许 TC01..TC05，逗号分隔）"; exit 2
    fi
    if [ -n "$CUSTOM_CASE_MAP" ]; then
        [ -z "$HOST_CASE_FILTER" ] || { err "--assign 与全局 --cases 不能同时使用"; exit 2; }
        validate_case_map || { err "--assign 格式/用例不合法，或同一设备被重复分配"; exit 2; }
        # 自定义映射时不套用默认两台分组，也不要求设备数量固定为 2。
        SPLIT_CASES=0
        for s in $(printf '%s' "$DEVICES" | tr ',' ' '); do
            assigned=$(assigned_cases "$s")
            [ -n "$assigned" ] || { err "设备 $s 没有 --assign 用例映射"; exit 2; }
        done
    fi
    if [ "$SPLIT_CASES" -eq 1 ]; then
        oldifs=$IFS; IFS=','; set -- $DEVICES; IFS=$oldifs
        ndev=$#
        case "$ndev" in
            1) SPLIT_CASES=0 ;;   # 只有一台时不拆，仍跑全部 5 个用例
            2) GROUP_D1=$1; GROUP_D2=$2 ;;
            *) err "watch1 分组模式目前只支持 1 或 2 台设备；当前 $ndev 台。请用 --devices S1,S2 指定，或加 --no-split"; exit 2 ;;
        esac
    fi
    say "watch.sh  设备: $DEVICES"
    say "输出: $RUNS   投递: $TRANSFER   dry-run: $DRY"
    run_with_retry() { # $1=serial；失败自动重试 --retries 次；XPM 拦截额外自动修复一次
        rs=$1; n=0; remediated=0
        while :; do
            run_one "$rs" && return 0
            # 设备报 EXEC_BLOCKED（XPM 拦截非应用市场二进制）→ 尝试自动开安全开关后额外重试
            if [ "$remediated" -eq 0 ] && grep -q 'EXEC_BLOCKED' "$RUNS/$rs/result.json" 2>/dev/null; then
                remediated=1
                warn "$rs 系统禁止执行非应用市场二进制（XPM）。尝试自动开启「运行来自非应用市场的扩展程序」开关…"
                if enable_nonmarket_switch "$rs"; then
                    ok "$rs 安全开关已开启，额外重试一次（不计入 --retries）"
                    [ -d "$RUNS/$rs" ] && mv -f "$RUNS/$rs" "$RUNS/$rs.attempt_blocked" 2>/dev/null
                    sleep "$RETRY_DELAY"
                    continue
                fi
                err "$rs 自动开启失败。请手动打开「设置 > 隐私和安全 > 高级 > 运行来自非应用市场的扩展程序」（鸿蒙 PC 还需开启开发者选项），再重跑本脚本。"
            fi
            n=$((n + 1))
            [ "$n" -gt "$RETRIES" ] && return 1
            warn "$rs 第 $n 次失败，${RETRY_DELAY}s 后重试（最多 $RETRIES 次）"
            [ -d "$RUNS/$rs" ] && mv -f "$RUNS/$rs" "$RUNS/$rs.attempt$n" 2>/dev/null
            sleep "$RETRY_DELAY"
        done
    }

    FAILED=0
    if [ "$PARALLEL" -le 1 ]; then
        for s in $(printf '%s' "$DEVICES" | tr ',' ' '); do
            run_with_retry "$s" || FAILED=$((FAILED + 1))
        done
    else
        say "并行度: $PARALLEL"
        running=0
        for s in $(printf '%s' "$DEVICES" | tr ',' ' '); do
            ( run_with_retry "$s" || echo "$s" >> "$RUNS/.failed" ) &
            running=$((running + 1))
            if [ "$running" -ge "$PARALLEL" ]; then wait; running=0; fi
        done
        wait
        [ -f "$RUNS/.failed" ] && FAILED=$(grep -c . "$RUNS/.failed")
    fi
    { printf '# 多机汇总 %s\n\n| 设备 | 分配用例 | 状态 | 结果 |\n|---|---|---|---|\n' "$(date '+%F %T')"
      for s in $(printf '%s' "$DEVICES" | tr ',' ' '); do
        printf '| %s | %s | %s | %s |\n' "$s" "$(cat "$RUNS/$s/cases" 2>/dev/null || echo ALL)" "$(cat "$RUNS/$s/state" 2>/dev/null || echo MISSING)" "$(cat "$RUNS/$s/result.json" 2>/dev/null || echo -)"
      done; } > "$RUNS/summary.md"
    say ""; say "汇总: $RUNS/summary.md   失败: $FAILED"
    [ "$FAILED" -eq 0 ] && exit 0 || exit 1
fi

# ─────────────────────── 设备模式（被投递后执行）───────────────────────
# ─────────────────────────── 配置 ───────────────────────────
OWNER=${GITCODE_OWNER:-u011317173}
MODEL_OWNER=${GITCODE_MODEL_OWNER:-Andyyliu}
SKILLS_OWNER=${GITCODE_SKILLS_OWNER:-u011317173}
UPSTREAM_OWNER=${GITCODE_UPSTREAM_OWNER:-u011317173}
GIT_USER=${GITCODE_USER:-}
# 令牌不内置默认值：用 GITCODE_TOKEN 环境变量或 --token 传入（只读权限即可 clone + 下权重）
TOKEN=${GITCODE_TOKEN:-}
if [ -f "$HOME/.git-credentials" ]; then
    # 用户名/令牌以 host 投递的凭据文件为准（LFS Basic 认证才不会用错用户名）
    [ -n "$TOKEN" ] || TOKEN=$(sed -n "s|.*://[^:]*:\([^@]*\)@gitcode.com.*|\1|p" "$HOME/.git-credentials" 2>/dev/null | head -1)
    [ -n "$GIT_USER" ] || GIT_USER=$(sed -n "s|.*://\([^:]*\):[^@]*@gitcode.com.*|\1|p" "$HOME/.git-credentials" 2>/dev/null | head -1)
fi
GIT_USER=${GIT_USER:-Andyyliu}
WS=${WORKSPACE:-$HOME/projects}
SKILLS=${SKILLS_DIR_ARG:-${SKILLS_DIR:-$WS/skills_ext}}
MODELS=${MODELS_DIR_ARG:-${MODELS_DIR:-$WS/models_inner}}
repo_dir() { case "$1" in models_inner) printf %s "$MODELS" ;; *) printf %s "$SKILLS" ;; esac; }
PKG=$MODELS/kirinx90-gemma4-E2B-mobile
ENGINE=$PKG/engine
TOOLS=${TOOLS_DIR:-$HOME/.tools/ohos-llm-verify}
GITDIR=$TOOLS/portable-git
GITWRAP=$HOME/bin/git
PORTABLE_GIT_URL=${PORTABLE_GIT_URL:-https://harmonybrew.atomgit.com/bottles/portable-git-2.55.0_1.arm64_ohos.bottle.tar.gz}
LFS_ENDPOINT="https://gitcode.com/$OWNER/models.git/info/lfs"
CRED_FILE=$HOME/.git-credentials

# ── 仓库缓存机制（重复跑不重复下载）──
# 持久缓存目录保存 clone+权重+拼装产物；每次跑只把缓存复制到项目目录，跑完由主机删项目目录。
# 缓存目录脚本绝不删除（只删项目目录 projects/）。用 cache_version 而非 ~/.cache，避免被系统当缓存清理。
CACHE=${REPO_CACHE:-$HOME/cache_version}
USE_CACHE=${USE_CACHE:-1}   # 1=启用缓存（默认）；0=退回旧行为（直接在项目目录 clone/下载，不删项目目录）

# 把仓库相关全局变量指向某个根目录（缓存阶段指向 CACHE，测试阶段指向 WS）
set_repo_root() { # $1=根目录
    MODELS=$1/models_inner
    SKILLS=$1/skills_ext
    PKG=$MODELS/kirinx90-gemma4-E2B-mobile
    ENGINE=$PKG/engine
    MANIFEST=$MODELS/checksums/weights.lfs.txt
}

SKIP_CLONE=0
SKIP_WEIGHTS=0
KEEP_PARTS=0
FORCE_RECLONE=0
MD5_CHECK=1
SKIP_TESTS=0
CASE_FILTER=""          # 空=全部；否则逗号分隔 TC01..TC05
FROM_DIR=""
VERBOSE=0

TS=$(date +%Y%m%d_%H%M%S)
# clone 之前不能先建 $SKILLS/logs/…（会让 $WS/skills_ext 变成非空目录导致 git clone 失败），
# 所以早期日志先落在工作区根下的隐藏目录，clone 完成后整体搬进 skills_ext/logs/<ts>/。
EARLYLOG="$WS/.bootstrap-$TS"
LOGDIR="$SKILLS/logs/$TS"

# ─────────────────────────── 小工具 ───────────────────────────
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    C_RED=$(printf '\033[31m'); C_GRN=$(printf '\033[32m'); C_YEL=$(printf '\033[33m')
    C_CYA=$(printf '\033[36m'); C_DIM=$(printf '\033[2m'); C_OFF=$(printf '\033[0m')
else
    C_RED=; C_GRN=; C_YEL=; C_CYA=; C_DIM=; C_OFF=
fi

say()  { printf '%s\n' "$*"; }
step() { CURRENT_STEP="$*"; printf '\n%s==> %s%s\n' "$C_CYA" "$*" "$C_OFF"; }
info() { printf '    %s\n' "$*"; }
ok()   { printf '  %s[ OK ]%s %s\n' "$C_GRN" "$C_OFF" "$*"; }
warn() { printf '  %s[WARN]%s %s\n' "$C_YEL" "$C_OFF" "$*"; }
die()  {
    printf '  %s[FAIL]%s %s\n' "$C_RED" "$C_OFF" "$*" >&2
    # 参考线上看护：失败立即落结果，不能让 host 等到超时、更不能读到上一轮 PASS。
    # clone/准备阶段的日志也要能被 host 拉回，不能只留 EarlyLog 后指向不存在的 LOGDIR。
    if [ -n "${EARLYLOG:-}" ] && [ -d "$EARLYLOG" ] && [ "${LOGDIR:-}" != "$EARLYLOG" ]; then
        mkdir -p "${LOGDIR:-$HOME/ohos-watch}" 2>/dev/null || true
        cp -a "$EARLYLOG/." "${LOGDIR:-$HOME/ohos-watch}/" 2>/dev/null || true
    fi
    if command -v write_result_file >/dev/null 2>&1; then
        write_result_file 2 "${CURRENT_STEP:-准备阶段}" "$*"
    fi
    exit 2
}
vlog() { [ "$VERBOSE" -eq 1 ] && printf '  %s[dbg ]%s %s\n' "$C_DIM" "$C_OFF" "$*"; return 0; }

usage() { sed -n '2,35p' "$0" | sed 's/^# \{0,1\}//'; exit 0; }

while [ $# -gt 0 ]; do
    case "$1" in
        --workspace) WS=${2:?--workspace 需要目录}; shift 2 ;;
        --device)   shift ;;  # 由文件顶部 MODE 判定；不重建参数，保留空格与通配符边界
        --cases|-cases) CASE_FILTER=${2:?--cases 需要 TC01,TC02 形式}; shift 2 ;;
        --token)     TOKEN=${2:?--token 需要令牌}; shift 2 ;;
        --from)      FROM_DIR=${2:?--from 需要目录}; shift 2 ;;
        --models-dir) MODELS_DIR_ARG=${2:?}; shift 2 ;;
        --skills-dir) SKILLS_DIR_ARG=${2:?}; shift 2 ;;
        --skip-clone)   SKIP_CLONE=1; shift ;;
        --skip-weights) SKIP_WEIGHTS=1; shift ;;
        --keep-parts)   KEEP_PARTS=1; shift ;;
        --force-reclone) FORCE_RECLONE=1; shift ;;
        --no-md5)       MD5_CHECK=0; shift ;;
        --skip-tests)   SKIP_TESTS=1; shift ;;
        --verbose)   VERBOSE=1; shift ;;
        -h|--help)   usage ;;
        *) say "未知参数: $1（--help 查看用法）"; exit 2 ;;
    esac
done

SKILLS=${SKILLS_DIR_ARG:-${SKILLS_DIR:-$WS/skills_ext}}
MODELS=${MODELS_DIR_ARG:-${MODELS_DIR:-$WS/models_inner}}
PKG=$MODELS/kirinx90-gemma4-E2B-mobile
ENGINE=$PKG/engine
LOGDIR="$SKILLS/logs/$TS"
EARLYLOG="$WS/.bootstrap-$TS"

preflight_scan() {
    step "0/8 目录预检（只判断存在性，不做任何安装/下载）"
    if [ "$USE_CACHE" -eq 1 ]; then
        info "缓存机制: 开（缓存目录 $CACHE；项目目录 $WS 跑完由主机清理）"
        for r in models_inner skills_ext; do
            t=$CACHE/$r
            if [ -d "$t/.git" ]; then
                info "缓存 $r: 已存在 → 校验 + 联网更新到最新，再复制到项目目录"
            else
                info "缓存 $r: 不存在 → 将 clone 到缓存（首次需下载）"
            fi
        done
        return 0
    fi
    for r in models_inner skills_ext; do
        t=$(repo_dir "$r")
        if [ -d "$t/.git" ]; then
            info "$r: 已存在 → 将做完整性校验（md5/git），通过则跳过 clone"
        elif [ -e "$t" ]; then
            info "$r: 存在但不是 git 仓库 → 将备份后 clone"
        else
            info "$r: 不存在 → 将 clone"
        fi
    done
}

need_cmd() { command -v "$1" >/dev/null 2>&1 || die "缺少必需命令: $1"; }

check_base() {
    step "1/8 基础环境自检"
    for c in curl tar awk sed grep base64 md5sum sha256sum cat mkdir; do need_cmd "$c"; done
    [ -x /bin/sh ] || die "缺少 /bin/sh"
    info "shell: $0 / $(uname -s 2>/dev/null) $(uname -m 2>/dev/null)"
    info "工作目录: $WS"
    info "日志目录: $LOGDIR（准备阶段临时写入 $EARLYLOG）"
    mkdir -p "$WS" "$EARLYLOG" "$TOOLS" "$HOME/bin" || die "无法创建工作目录"
    ok "base 命令齐全（curl/tar/awk/sed/md5sum/sha256sum/base64）"
}

# ─────────────────────── 2. 确保有 git ───────────────────────
ensure_git() {
    step "2/8 git"
    if command -v git >/dev/null 2>&1 && git --version >/dev/null 2>&1; then
        GIT=$(command -v git)
        ok "已有 git: $($GIT --version 2>&1 | head -1)"
        return 0
    fi
    if [ -x "$GITWRAP" ]; then
        if "$GITWRAP" --version >/dev/null 2>&1; then
            GIT=$GITWRAP
            ok "复用已装 portable-git: $("$GIT" --version)"
            return 0
        fi
        warn "~/bin/git 存在但跑不起来（$("$GITWRAP" --version 2>&1 | head -1)），转为重装"
    fi
    info "系统没有 git（本机 HarmonyOS 默认无），安装 portable-git 到 $GITDIR"
    mkdir -p "$GITDIR"
    BOTTLE=$TOOLS/portable-git.tar.gz
    if [ ! -s "$BOTTLE" ]; then
        case "$PORTABLE_GIT_URL" in
            file://*|/*) cp "$PORTABLE_GIT_URL" "$BOTTLE" || die "复制瓶失败: $PORTABLE_GIT_URL" ;;
            *) curl -fL --connect-timeout 20 --retry 3 --retry-delay 3 -o "$BOTTLE" "$PORTABLE_GIT_URL" \
                 || die "下载 portable-git 失败: $PORTABLE_GIT_URL（可用 PORTABLE_GIT_URL 换镜像/本地文件）" ;;
        esac
    fi
    # 瓶完整性预检：缓存只判过"非空"，部分下载或 HTML 错误页也会被当瓶复用，这里显式校验并自清理
    if ! tar -tzf "$BOTTLE" >/dev/null 2>&1; then
        rm -f "$BOTTLE"
        die "portable-git 瓶损坏（缓存已删除，重跑本脚本可重新下载）: $BOTTLE"
    fi
    rm -rf "$GITDIR"/* 2>/dev/null; tar -xzf "$BOTTLE" -C "$GITDIR" || die "解包 portable-git 失败"
    # 瓶子解包后是 <GITDIR>/portable-git/<ver>/bin/git（多一层，别用 -maxdepth 卡死）
    GITBIN=$(find "$GITDIR" -type f -name git 2>/dev/null | grep '/bin/git$' | head -1)
    [ -n "$GITBIN" ] || die "解包后找不到 bin/git（瓶结构异常）"
    GROOT=$(dirname "$(dirname "$GITBIN")")
    # portable-git 的 HTTPS 传输需要 bin 与 libexec/git-core 同时在 PATH（否则 unable to find remote helper）
    HC="$GROOT/libexec/git-core"
    if [ -f "$HC/git-remote-http" ]; then
        for n in git-remote-https git-remote-ftp git-remote-ftps; do
            if [ -e "$HC/$n" ]; then rm -f "$HC/$n"; cp -f "$HC/git-remote-http" "$HC/$n" 2>/dev/null; fi
        done
    fi
    cat > "$GITWRAP" <<EOF
#!/bin/sh
R=$GROOT
PATH="\$R/bin:\$R/libexec/git-core:\$PATH"
export PATH
exec "\$R/bin/git" "\$@"
EOF
    chmod 755 "$GITWRAP" 2>/dev/null
    GIT=$GITWRAP
    [ -x "$GIT" ] || die "生成的 git 包装不可执行: $GIT"
    # 冒烟测试保留真实报错：原来 >/dev/null 会把 loader/兼容性错误吞掉，只剩"无法运行"无从排查
    if gver=$("$GIT" --version 2>&1); then
        ok "已安装: $("$GIT" --version) → $GROOT"
    else
        case "$gver" in
            *"Operation not permitted"*|*"Permission denied"*|*"can't execute"*)
                # 鸿蒙 XPM（执行权限管理）拦截非应用市场二进制：不是瓶损坏，重装无用。
                # 标记 EXEC_BLOCKED 供主机侧自动开启安全开关；同时给出明确的人工指引。
                die "EXEC_BLOCKED 系统禁止执行非应用市场的二进制（鸿蒙 XPM 拦截，非瓶损坏）。请打开「设置 > 隐私和安全 > 高级 > 运行来自非应用市场的扩展程序」开关（鸿蒙 PC 还需在「设置 > 系统」开启开发者选项），然后重跑；主机侧 watch.sh 也会尝试自动开启。原始报错: $(printf '%s' "$gver" | head -1)"
                ;;
            *)
                die "portable-git 无法运行: $GIT（真实报错: $(printf '%s' "$gver" | head -2 | tr '\n' ' ')）。常见原因：瓶内二进制与本系统不兼容或损坏；可 rm -rf $GITDIR $BOTTLE 后重跑强制重装"
                ;;
        esac
    fi
}

# ─────────────────────── 3. clone 两个仓 ───────────────────────
write_cred() {
    printf 'https://%s:%s@gitcode.com\n' "$GIT_USER" "$TOKEN" > "$CRED_FILE" || die "写 $CRED_FILE 失败"
    chmod 600 "$CRED_FILE" 2>/dev/null || warn "chmod 600 $CRED_FILE 失败（权限可能为 660，注意保密）"
}

promote_logs() {
    mkdir -p "$LOGDIR" || die "无法创建日志目录 $LOGDIR"
    if [ -d "$EARLYLOG" ]; then
        for f in "$EARLYLOG"/*; do [ -e "$f" ] && mv -f "$f" "$LOGDIR/" 2>/dev/null; done
        rmdir "$EARLYLOG" 2>/dev/null || true
    fi
}

verify_repo() { # $1=目录；返回 0=可用，非 0 时 stdout 给原因
    d=$1
    [ -d "$d/.git" ] || { echo "没有 .git 目录"; return 1; }
    "$GIT" -C "$d" rev-parse --verify -q HEAD >/dev/null 2>&1 || { echo "HEAD 无效（对象缺失）"; return 1; }
    # 权威清单 md5：只校验"已存在且不是 LFS 指针"的文件，缺失/指针不算错（首次 clone 必然如此）
    if [ "$MD5_CHECK" -eq 1 ] && [ -f "$d/checksums/md5.txt" ]; then
        out=$("$GIT" -C "$d" rev-parse --short HEAD 2>/dev/null)
        vlog "md5 校验 $d (HEAD=$out)"
        if [ -f "$d/scripts/verify_checksums.sh" ]; then
            log=$TOOLS/verify-$(basename "$d").log
            sh "$d/scripts/verify_checksums.sh" > "$log" 2>&1
            if ! grep -q '不一致=0' "$log"; then
                echo "checksums/md5.txt 校验不一致（见 $log）"
                return 1
            fi
        fi
    fi
    return 0
}

update_repo_to_latest() { # $1=仓库目录 $2=仓库名；fetch 对比远端，落后则 reset --hard 到最新
    d=$1; rn=$2
    br=$("$GIT" -C "$d" rev-parse --abbrev-ref HEAD 2>/dev/null) || return 0
    [ -n "$br" ] || return 0
    if "$GIT" -C "$d" -c credential.helper="store --file=$CRED_FILE" fetch origin "$br" >"$EARLYLOG/fetch-$rn.log" 2>&1; then
        lh=$("$GIT" -C "$d" rev-parse HEAD 2>/dev/null)
        rh=$("$GIT" -C "$d" rev-parse FETCH_HEAD 2>/dev/null)
        if [ -n "$rh" ] && [ "$lh" != "$rh" ]; then
            info "$rn 落后远端（$(printf '%s' "$lh" | cut -c1-7) → $(printf '%s' "$rh" | cut -c1-7)），更新到最新"
            "$GIT" -C "$d" reset --hard FETCH_HEAD >>"$EARLYLOG/fetch-$rn.log" 2>&1 || warn "$rn 更新失败，沿用现有版本"
        else
            info "$rn 已是最新（$(printf '%s' "$lh" | cut -c1-7)）"
        fi
    else
        warn "$rn 联网 fetch 失败（网络？），沿用现有版本"
    fi
}

clone_repos() {
    step "3/8 clone 仓库（存在则校验，不存在/损坏才 clone）"
    if [ "$SKIP_CLONE" -eq 1 ]; then
        info "已指定 --skip-clone，跳过"
    else
        [ -n "$TOKEN" ] || die "缺少令牌：请先 export GITCODE_TOKEN=<你的 GitCode 访问令牌>（或 --token 传入；只读权限即可 clone 和下载权重）"
        write_cred
        try_clone() { # $1=repo $2=owner
            r=$1; o=$2; target=$(repo_dir "$r")
            "$GIT" -c credential.helper="store --file=$CRED_FILE" -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=60 \
                clone "https://gitcode.com/$o/$r.git" "$target" >"$EARLYLOG/clone-$r.log" 2>&1
        }
        for r in models_inner skills_ext; do
            target=$(repo_dir "$r")
            if [ -e "$target" ] && [ ! -d "$target/.git" ]; then
                die "$target 已存在但不是 git 仓库（残留？），请移走或换 --workspace"
            fi
            if [ "$FORCE_RECLONE" -eq 0 ] && [ -d "$target/.git" ]; then
                if reason=$(verify_repo "$target"); then
                    update_repo_to_latest "$target" "$r"
                    ok "$r 已存在且校验通过（HEAD $("$GIT" -C "$target" rev-parse --short HEAD 2>/dev/null)），跳过 clone"
                    continue
                fi
                warn "$r 校验未通过：$reason"
                broken="$target.broken.$TS"
                info "先备份为 $(basename "$broken")，再重新 clone"
                mv "$target" "$broken" || die "无法移动损坏目录 $target"
            fi
            if [ "$FORCE_RECLONE" -eq 1 ] && [ -e "$target" ]; then
                # 强制重克隆也必须先移走旧目录，否则 git clone 会因目标非空而失败。
                broken="$target.before-force.$TS"
                info "强制重克隆：先备份为 $(basename "$broken")"
                mv "$target" "$broken" || die "无法备份旧仓库 $target"
            fi
            # 模型仓优先用 fork
            case "$r" in
                models_inner) FIRST=${MODEL_OWNER:-Andyyliu}; SECOND=${UPSTREAM_OWNER:-u011317173} ;;
                *)            FIRST=${SKILLS_OWNER:-u011317173}; SECOND=${MODEL_OWNER:-Andyyliu} ;;
            esac
            info "clone $r（优先 $FIRST）…"
            if try_clone "$r" "$FIRST"; then
                ok "$r ← $FIRST @ $("$GIT" -C "$target" rev-parse --short HEAD 2>/dev/null)"
            elif [ "$SECOND" != "$FIRST" ] && try_clone "$r" "$SECOND"; then
                warn "$r 在 $FIRST 取不到，已回退 $SECOND"
                ok "$r ← $SECOND @ $("$GIT" -C "$target" rev-parse --short HEAD 2>/dev/null)"
            else
                tail -5 "$EARLYLOG/clone-$r.log"; die "clone $r 失败（检查令牌/网络/仓库是否存在）"
            fi
        done
    fi
    promote_logs
    [ -d "$PKG" ] || die "模型包目录不存在: $PKG"
    [ -d "$SKILLS" ] || die "测试仓目录不存在: $SKILLS"
}

# ─────────────────────── 4. 拉 LFS 权重 ───────────────────────
MANIFEST="$MODELS/checksums/weights.lfs.txt"

weights_complete() {
    # 形态 A：已拼装完成（默认跑完会删分片，此时只看两个成品）
    if [ -f "$PKG/embed/embed_table.bin" ] && [ -f "$PKG/shared/weight_0.weight" ]; then
        s1=$(wc -c < "$PKG/embed/embed_table.bin" | tr -d ' ')
        s2=$(wc -c < "$PKG/shared/weight_0.weight" | tr -d ' ')
        [ "$s1" -gt 5000000000 ] && [ "$s2" -gt 4000000000 ] && return 0
    fi
    # 形态 B：LFS 分片齐全且字节数正确
    [ -f "$MANIFEST" ] || return 1
    while read -r oid size path rest; do
        case "$oid" in ''|\#*) continue ;; esac
        [ ${#oid} -eq 64 ] || continue
        f="$PKG/$path"
        [ -f "$f" ] || return 1
        [ "$(wc -c < "$f" | tr -d ' ')" = "$size" ] || return 1
    done < "$MANIFEST"
    return 0
}

copy_from_dir() {
    src=$1
    info "从 $src 复制权重"
    while read -r oid size path rest; do
        case "$oid" in ''|\#*) continue ;; esac
        [ ${#oid} -eq 64 ] || continue
        s="$src/$path"; d="$PKG/$path"
        [ -f "$s" ] || die "源缺少: $s"
        mkdir -p "$(dirname "$d")"
        ln -f "$s" "$d" 2>/dev/null || cp -f "$s" "$d" || die "复制失败: $s"
    done < "$MANIFEST"
    ok "权重已就位（$src）"
}

download_weights() {
    [ -n "$TOKEN" ] || die "需要令牌（GITCODE_TOKEN 或 --token）"
    AUTH=$(printf '%s:%s' "$GIT_USER" "$TOKEN" | base64 | tr -d '\n')
    BATCH=$TOOLS/lfs-batch.json
    BODY=$TOOLS/lfs-request.json

    # 组装 batch 请求体
    OBJS=$(awk 'NF && $1 !~ /^#/ && length($1)==64 {printf "%s{\"oid\":\"%s\",\"size\":%s}", (n++?",":""), $1, $2}' "$MANIFEST")
    [ -n "$OBJS" ] || die "清单 $MANIFEST 解析为空"
    printf '{"operation":"download","transfers":["basic"],"objects":[%s]}' "$OBJS" > "$BODY"

    info "请求 LFS batch API …"
    # 权重对象同时存在于多个仓（models_inner 的 fork / 上游 models_inner / 源 models）。
    # 优先用"你自己 clone 的那个仓"，这样只被邀请到 models_inner 的同事也能下权重，
    # 无需再单独申请 u011317173/models 的权限；依次回退。
    NEED=$(awk 'NF && $1 !~ /^#/ && length($1)==64' "$MANIFEST" | wc -l | tr -d ' ')
    LFS_REPOS=${GITCODE_LFS_REPO:-"$MODEL_OWNER/models_inner $UPSTREAM_OWNER/models_inner $OWNER/models"}
    BATCH_OK=""
    for r in $LFS_REPOS; do
        code=$(curl -sS --connect-timeout 20 --max-time 300 -X POST "https://gitcode.com/$r.git/info/lfs/objects/batch" \
            -H 'Accept: application/vnd.git-lfs+json' -H 'Content-Type: application/vnd.git-lfs+json' \
            -H "Authorization: Basic $AUTH" -d @"$BODY" -o "$BATCH" -w '%{http_code}' 2>/dev/null)
        got=$(tr ',' '\n' < "$BATCH" 2>/dev/null | grep -c '"href"')
        if [ "$code" = "200" ] && [ "$got" -ge "$NEED" ]; then
            BATCH_OK=$r
            info "LFS 源: $r（$got/$NEED 个对象可下载）"
            break
        fi
        info "LFS 源 $r 不可用（http=${code:-?}，可用对象 ${got:-0}/$NEED），换下一个"
    done
    [ -n "$BATCH_OK" ] || die "所有 LFS 源都取不到下载链接（令牌无读权限？试过: $LFS_REPOS）"

    MAP=$TOOLS/lfs-map.tsv
    # 用 index/substr 顺序扫描，不用正则（toybox awk 的 split/正则不认 "},{" 这类花括号）
    awk '{
        rest = $0
        while ((p = index(rest, "\"oid\":\"")) > 0) {
            s = substr(rest, p + 7)
            if ((q = index(s, "\"")) <= 0) break
            oid = substr(s, 1, q - 1)
            rest = substr(s, q + 1)
            p2 = index(rest, "\"href\":\"")
            if (p2 <= 0) break
            if (index(substr(rest, 1, p2), "\"oid\":\"") > 0) continue
            s2 = substr(rest, p2 + 8)
            if ((q2 = index(s2, "\"")) <= 0) break
            href = substr(s2, 1, q2 - 1)
            rest = substr(s2, q2 + 1)
            print oid "\t" href
        }
    }' "$BATCH" > "$MAP"
    [ -s "$MAP" ] || { head -c 400 "$BATCH"; die "LFS batch 响应里没有下载链接（令牌无权限？）"; }

    idx=0; total=$(awk 'NF && $1 !~ /^#/ && length($1)==64' "$MANIFEST" | wc -l | tr -d ' ')
    while read -r oid size path rest; do
        case "$oid" in ''|\#*) continue ;; esac
        [ ${#oid} -eq 64 ] || continue
        idx=$((idx + 1))
        dst="$PKG/$path"
        mkdir -p "$(dirname "$dst")"
        if [ -f "$dst" ] && [ "$(wc -c < "$dst" | tr -d ' ')" = "$size" ]; then
            ok "[$idx/$total] 跳过已有 $path"
            continue
        fi
        href=$(awk -v o="$oid" '$1==o {print $2; exit}' "$MAP")
        [ -n "$href" ] || die "[$idx/$total] 清单对象在 LFS 上不存在: $path"
        info "[$idx/$total] $path ($(awk -v s="$size" 'BEGIN{printf "%.2f", s/1e9}') GB)"
        curl -fL --connect-timeout 20 --retry 3 --retry-delay 5 --max-time 7200 \
            -o "$dst.part.tmp" "$href" 2>"$TOOLS/curl-$idx.err" \
            || { tail -2 "$TOOLS/curl-$idx.err"; rm -f "$dst.part.tmp"; die "下载失败: $path"; }
        got=$(wc -c < "$dst.part.tmp" | tr -d ' ')
        [ "$got" = "$size" ] || { rm -f "$dst.part.tmp"; die "大小不符 $path: 期望 $size 实得 $got"; }
        mv -f "$dst.part.tmp" "$dst"
        ok "[$idx/$total] 完成 $path"
    done < "$MANIFEST"
}

fetch_weights() {
    step "4/8 外置权重（10.47 GB）"
    if weights_complete; then
        ok "权重已就位（拼装产物或分片齐全），跳过下载"
        return 0
    fi
    if [ "$SKIP_WEIGHTS" -eq 1 ]; then
        die "指定了 --skip-weights，但分片与拼装产物都不完整（去掉该参数重跑即可下载）"
    fi
    if [ -n "$FROM_DIR" ]; then
        copy_from_dir "$FROM_DIR"
    else
        [ -f "$MANIFEST" ] || die "缺少清单: $MANIFEST"
        download_weights
    fi
    weights_complete || die "权重不完整（可重跑本脚本续传，或 --from 指向已有完整包）"
}

# ─────────────────────── 5. 校验 + 拼装 ───────────────────────
assemble() {
    step "5/8 校验与拼装"
    if [ -x "$MODELS/scripts/verify_checksums.sh" ] || [ -f "$MODELS/scripts/verify_checksums.sh" ]; then
        info "校验分片 md5 …"
        sh "$MODELS/scripts/verify_checksums.sh" > "$LOGDIR/verify-parts.log" 2>&1
        tail -2 "$LOGDIR/verify-parts.log" | sed 's/^/    /'
        grep -q '不一致=0' "$LOGDIR/verify-parts.log" || { tail -10 "$LOGDIR/verify-parts.log"; die "分片 md5 不一致"; }
        ok "分片校验通过（不一致=0）"
    else
        warn "没找到 scripts/verify_checksums.sh，跳过分片校验"
    fi

    if [ -f "$PKG/embed/embed_table.bin" ] && [ -f "$PKG/shared/weight_0.weight" ]; then
        ok "拼装产物已存在，跳过 reassemble"
    else
        info "reassemble（拼装 5.5 GB + 4.56 GB）…"
        ( cd "$PKG" && sh ./reassemble.sh ) > "$LOGDIR/reassemble.log" 2>&1 || { tail -10 "$LOGDIR/reassemble.log"; die "reassemble 失败"; }
        ok "拼装完成"
    fi

    sh "$MODELS/scripts/verify_checksums.sh" > "$LOGDIR/verify-final.log" 2>&1
    tail -2 "$LOGDIR/verify-final.log" | sed 's/^/    /'
    grep -q '不一致=0' "$LOGDIR/verify-final.log" || die "成品 md5 不一致"

    if [ "$KEEP_PARTS" -eq 0 ]; then
        info "删除 LFS 分片（回收约 10.4 GB；--keep-parts 可保留）"
        rm -f "$PKG"/embed/embed_table.bin.part* "$PKG"/shared/weight_0.weight.part*
    fi
}

# ─────────────────────── 缓存准备 / 复制到项目目录 ───────────────────────
# 所有 clone/更新/下权重/拼装都在持久缓存里完成；项目目录只是缓存的一次性副本。
prepare_cache() {
    step "3/8 准备缓存仓库（$CACHE）"
    mkdir -p "$CACHE" || die "无法创建缓存目录 $CACHE"
    rm -rf "$CACHE"/.prep-* 2>/dev/null   # 只留本次 prep 日志（缓存仓库本身不动）
    set_repo_root "$CACHE"
    EARLYLOG="$CACHE/.prep-early-$TS"
    LOGDIR="$CACHE/.prep-$TS"
    mkdir -p "$EARLYLOG"
    clone_repos      # 不存在则 clone；存在则校验 + 联网更新到最新
    fetch_weights    # 权重下到缓存（已完整则跳过）
    assemble         # 校验 + 拼装，产物留缓存、删分片
    ok "缓存就绪: $CACHE"
}

copy_cache_to_ws() {
    step "3.5/8 复制缓存 → 项目目录（$WS）"
    # 先清空项目目录旧仓：上次失败残留也会被清掉，保证从缓存干净复制，互不污染
    rm -rf "$WS/models_inner" "$WS/skills_ext"
    mkdir -p "$WS"
    info "cp -a 缓存仓库 → 项目目录（约 10GB，本地复制，不联网）…"
    cp -a "$CACHE/models_inner" "$WS/models_inner" || die "复制 models_inner 失败（缓存→项目目录）"
    cp -a "$CACHE/skills_ext" "$WS/skills_ext" || die "复制 skills_ext 失败（缓存→项目目录）"
    # 恢复仓库全局指向项目目录；日志目录用项目目录（供主机拉回后再删项目目录）
    set_repo_root "$WS"
    EARLYLOG="$WS/.bootstrap-$TS"
    LOGDIR="$SKILLS/logs/$TS"
    mkdir -p "$LOGDIR"
    cp -a "$CACHE/.prep-$TS/." "$LOGDIR/" 2>/dev/null   # prep 日志并入，主机一次性拉回
    ok "项目目录就绪（从缓存复制，未重新下载）"
}

# ─────────────────────── 6. 生成用例配置 ───────────────────────
gen_configs() {
    step "6/8 生成 4 个用例配置"
    for f in tokenizer.json prefill/prefill.omc decode/decode.omc model.local.json; do
        [ -f "$PKG/$f" ] || die "模型包缺少 $f（先跑 --from 或 reassemble）"
    done
    [ -x "$ENGINE/bbit" ] || chmod +x "$ENGINE/bbit" 2>/dev/null || true
    [ -x "$ENGINE/bbit" ] || die "引擎不可执行: $ENGINE/bbit"
    BASE="{
  \"tokenizer_type\": \"BPE\",
  \"tokenizer_path\": \"$PKG/tokenizer.json\",
  \"model_path_prefill\": \"$PKG/prefill/prefill.omc\",
  \"model_path_decode\": \"$PKG/decode/decode.omc\",
  \"model_meta_config\": \"$PKG/model.local.json\",
  \"model_weight_dir_prefill\": \"$PKG/prefill/weight\",
  \"model_weight_dir_decode\": \"$PKG/decode/weight\","
    LONG='In the history of computing, the term artificial intelligence was first coined at a workshop held on the campus of Dartmouth College in the summer of nineteen fifty six. The proposal for that workshop was written by John McCarthy, Marvin Minsky, Nathaniel Rochester and Claude Shannon, and it laid out a bold conjecture: that every aspect of learning or any other feature of intelligence can in principle be described so precisely that a machine can be made to simulate it. The single most important idea that eventually made'

    write_case() { # $1=文件名 $2=sentences 数组文本
        printf '%s\n  "sentences": %s\n}\n' "$BASE" "$2" > "$PKG/$1"
        vlog "生成 $PKG/$1"
    }
    s() { printf '{"prompt": "%s", "maxGenTokens": %s, "topK": 1, "topP": 1.0, "temperature": 1.0, "seed": 99, "repetitionPenalty": 1.0, "stopSeq": ["<turn|>", "<eos>", "<|endoftext|>"]}' "$1" "$2"; }

    write_case tc_basic.json "[$(s 'Hello, my name is' 32)]"
    write_case tc_multi.json "[$(s 'The capital of France is' 32), $(s 'The sky is' 32), $(s 'The quick brown fox jumps over the lazy' 32), $(s '1, 2, 3, 4, 5,' 32), $(s 'Once upon a time, there was a little cat named' 24)]"
    write_case tc_chat.json "[$(s '<|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n' 32), $(s '<|turn>user\n用一句中文介绍你自己。<turn|>\n<|turn>model\n' 32)]"
    write_case tc_long.json "[$(s "$LONG" 16)]"
    ok "tc_basic / tc_multi / tc_chat / tc_long 已生成"
}

# ─────────────────────── 7. 跑 5 个用例 ───────────────────────
PASS=0
FAIL=0
RESULTS=""
CASE_JSON=""

record() { # $1=id $2=name $3=PASS|FAIL $4=detail
    RESULTS="$RESULTS$1|$2|$3|$4
"
    # 与线上参考的 result.txt 对齐：逐用例保存结果与耗时，供 host 直接汇总。
    detail_esc=$(printf '%s' "$4" | sed 's/\\/\\\\/g; s/"/\\"/g' | tr '\n' ' ')
    CASE_JSON="${CASE_JSON}${CASE_JSON:+,}{\"id\":\"$1\",\"result\":\"$3\",\"detail\":\"$detail_esc\"}"
    if [ "$3" = "PASS" ]; then
        PASS=$((PASS + 1)); ok "$1 $2 → PASS  $4"
    else
        FAIL=$((FAIL + 1)); printf '  %s[FAIL]%s %s %s → FAIL  %s\n' "$C_RED" "$C_OFF" "$1" "$2" "$4"
    fi
}

check_status() { grep -q -- '-> status' "$1" && ! grep -q -- '-> status [^0]' "$1"; }
check_flow() {
    line=$(grep -o 'bbit flow: [0-9]*/[0-9]* passed' "$1" | tail -1)
    [ -n "$line" ] || return 1
    a=$(printf '%s' "$line" | sed 's/.*flow: \([0-9]*\)\/.*/\1/')
    b=$(printf '%s' "$line" | sed 's/.*\/\([0-9]*\) passed.*/\1/')
    [ "$a" = "$b" ]
}

run_case() { # $1=id $2=name $3=cfg $4=keywords
    id=$1; name=$2; cfg=$3; kws=$4
    log=$LOGDIR/$id.log
    t0=$(date +%s)
    LD_LIBRARY_PATH="$ENGINE:/system/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$ENGINE/bbit" --config "$PKG/$cfg" > "$log" 2>&1
    rc=$?
    t1=$(date +%s)
    dur=$((t1 - t0))
    st=0; check_status "$log" || st=1
    fl=0; check_flow "$log" || fl=1
    kw=0
    if [ -n "$kws" ]; then
        for k in $kws; do grep -q -- "$k" "$log" || kw=1; done
    fi
    gen=$(grep -o 'generated:.*' "$log" | head -1 | sed 's/generated: *//')
    if [ "$rc" -eq 0 ] && [ "$st" -eq 0 ] && [ "$fl" -eq 0 ] && [ "$kw" -eq 0 ]; then
        record "$id" "$name" PASS "${dur}s  ${gen}"
    else
        record "$id" "$name" FAIL "rc=$rc status_ok=$((1-st)) flow_ok=$((1-fl)) kw_ok=$((1-kw)) ${dur}s"
        tail -6 "$log" | sed 's/^/        /'
    fi
}

should_run_case() { # $1=TC01..TC05；CASE_FILTER 为空时全部执行
    [ -z "$CASE_FILTER" ] && return 0
    case ",$CASE_FILTER," in *",$1,"*) return 0 ;; *) return 1 ;; esac
}

run_tests() {
    step "7/8 执行用例（${CASE_FILTER:-TC01–TC05}）"
    export LD_LIBRARY_PATH="$ENGINE:/system/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

    if should_run_case TC01; then
        # TC01 引擎自检
        t0=$(date +%s)
        "$ENGINE/bbit" --check > "$LOGDIR/TC01.log" 2>&1
        rc=$?
        t1=$(date +%s)
        line=$(grep -o 'bbit --check: [0-9]*/[0-9]* passed' "$LOGDIR/TC01.log" | tail -1)
        if [ "$rc" -eq 0 ] && [ -n "$line" ]; then
            a=$(printf '%s' "$line" | sed 's/.*: \([0-9]*\)\/.*/\1/')
            b=$(printf '%s' "$line" | sed 's/.*\/\([0-9]*\) passed.*/\1/')
            if [ "$a" = "$b" ]; then record TC01 "引擎自检" PASS "$((t1-t0))s  $line"
            else record TC01 "引擎自检" FAIL "$line"; fi
        else
            record TC01 "引擎自检" FAIL "rc=$rc"
            tail -6 "$LOGDIR/TC01.log" | sed 's/^/        /'
        fi
    fi

    if should_run_case TC02; then run_case TC02 "基础出字"        tc_basic.json "Alex"; fi
    if should_run_case TC03; then run_case TC03 "多 prompt 一致性" tc_multi.json "Paris blue dog 6"; fi
    if should_run_case TC04; then run_case TC04 "对话模板（中/英）" tc_chat.json  "Paris"; fi
    if should_run_case TC05; then run_case TC05 "长 prompt 续写"   tc_long.json  ""; fi
}

# ─────────────────────── 8. 报告 ───────────────────────
write_report() {
    step "8/8 生成报告"
    MCOMMIT=$("$GIT" -C "$MODELS" rev-parse --short HEAD 2>/dev/null || echo unknown)
    SCOMMIT=$("$GIT" -C "$SKILLS" rev-parse --short HEAD 2>/dev/null || echo unknown)
    MEMGB=$(awk '/MemTotal/ {printf "%.1f", $2/1048576}' /proc/meminfo 2>/dev/null || echo "?")
    KERNEL=$(uname -srm 2>/dev/null)
    OWVER=$(param get const.product.software.version 2>/dev/null || echo unknown)
    MODEL=$(param get const.product.model 2>/dev/null || echo unknown)
    RESULT_ROW=$(printf '%s' "$RESULTS" | while IFS='|' read -r id name res detail; do
        [ -n "$id" ] && printf '| %s | %s | **%s** | %s |\n' "$id" "$name" "$res" "$detail"
    done)
    REPORT=$LOGDIR/REPORT.md
    {
        printf '# KirinX90 gemma-4-E2B-it 出字验收报告\n\n'
        printf '> 由 `scripts/bootstrap_and_test.sh` 于 %s 自动生成\n\n' "$(date '+%Y-%m-%d %H:%M:%S')"
        printf '## 环境\n\n| 项 | 值 |\n|---|---|\n'
        printf '| 设备 | %s |\n' "$MODEL"
        printf '| 系统 | %s / HarmonyOS %s |\n' "$KERNEL" "$OWVER"
        printf '| 内存 | %s GB |\n' "$MEMGB"
        printf '| models_inner | `%s` |\n' "$MCOMMIT"
        printf '| skills_ext | `%s` |\n' "$SCOMMIT"
        printf '| 工作目录 | `%s` |\n' "$WS"
        printf '| 引擎 md5 | bbit `%s`, libcann `%s` |\n' "$(md5sum "$ENGINE/bbit" | awk '{print $1}')" "$(md5sum "$ENGINE/libcann_lm_engine.so" | awk '{print $1}')"
        printf '\n## 结果\n\n| ID | 用例 | 结果 | 输出/耗时 |\n|---|---|---|---|\n%s\n' "$RESULT_ROW"
        printf '\n**PASS=%s  FAIL=%s**\n\n' "$PASS" "$FAIL"
        printf '## 关键输出\n\n```\n'
        for id in TC01 TC02 TC03 TC04 TC05; do
            [ -f "$LOGDIR/$id.log" ] || continue
            printf '── %s ──\n' "$id"
            grep -E 'generated:|flow: |--check:' "$LOGDIR/$id.log" | head -12
            printf '\n'
        done | tee "$LOGDIR/key-output.txt"
        printf '```\n\n## 日志\n\n- 目录：`%s`\n' "$LOGDIR"
        printf -- '- 文件：%s\n' "$(ls "$LOGDIR" | tr '\n' ' ')"
        printf '\n## 结论\n\n'
        if [ "$FAIL" -eq 0 ]; then printf -- '- [x] 本次分配用例全部通过（%s）\n' "${CASE_FILTER:-TC01–TC05}"
        else printf -- '- [ ] 未全部通过：FAIL=%s，见上方日志\n' "$FAIL"; fi
    } > "$REPORT"
    ok "报告: $REPORT"
}

# 供主机侧（UI 模式）读取的结果文件：屏幕输出不可解析，结果以文件为准
write_result_file() { # $1=rc（缺省按 PASS/FAIL 推导） $2=阶段 $3=原因
    rc=${1:-$([ "$FAIL" -eq 0 ] && [ "$PASS" -gt 0 ] && echo 0 || echo 1)}
    stage=${2:-完成}
    reason=${3:-}
    rf=${RESULT_FILE:-${OHOS_HOME:-$HOME/ohos-watch}/result.json}
    mkdir -p "$(dirname "$rf")" 2>/dev/null || true
    mdl=$(param get const.product.model 2>/dev/null | head -1)
    esc() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g' | tr '\n' ' '; }
    if ! printf '{"device":"%s","run_id":"%s","pass":%s,"fail":%s,"rc":%s,"stage":"%s","reason":"%s","selected_cases":"%s","cases":[%s],"log":"%s","ts":"%s"}\n' \
        "$(esc "${mdl:-unknown}")" "$(esc "${WATCH_RUN_ID:-}")" "$PASS" "$FAIL" "$rc" "$(esc "$stage")" "$(esc "$reason")" \
        "$(esc "${CASE_FILTER:-TC01,TC02,TC03,TC04,TC05}")" "$CASE_JSON" "$(esc "$LOGDIR")" "$(date +%Y-%m-%dT%H:%M:%S)" > "$rf.tmp"; then
        printf '  [FAIL] 无法写结果临时文件: %s\n' "$rf.tmp" >&2; return 1
    fi
    if ! mv -f "$rf.tmp" "$rf"; then
        printf '  [FAIL] 无法提交结果文件: %s\n' "$rf" >&2; return 1
    fi
    vlog "结果文件: $rf"
}

write_current_run_id() { # 设备启动即写入 run_id + pid，供 host 存活检测与 --attach 接管
    d=${OHOS_HOME:-$HOME/ohos-watch}
    mkdir -p "$d" 2>/dev/null || die "无法创建控制目录: $d"
    printf '%s\n' "$$" > "$d/device.pid.tmp" || die "无法写入 device.pid"
    mv -f "$d/device.pid.tmp" "$d/device.pid" || die "无法提交 device.pid"
    RUNTIME_PIDFILE=$d/device.pid
    # 退出即撤销活动标记；被强杀时由 host 的 kill -0 判断 PID 是否仍存活。
    trap 'rm -f "$RUNTIME_PIDFILE"' EXIT
    [ -n "${WATCH_RUN_ID:-}" ] || return 0
    printf '%s\n' "$WATCH_RUN_ID" > "$d/current_run_id.tmp" || die "无法写入 current_run_id"
    mv -f "$d/current_run_id.tmp" "$d/current_run_id" || die "无法提交 current_run_id"
}

validate_workdirs() { # 缓存模式会清空/删除项目目录，必须挡住危险路径
    canon_dir() { mkdir -p "$1" 2>/dev/null && (cd "$1" && pwd -P); }
    home_real=$(canon_dir "$HOME") || die "无法解析 HOME: $HOME"
    WS=$(canon_dir "$WS") || die "无法创建工作目录: $WS"
    case "$WS" in ""|"/"|"$home_real") die "不安全的工作目录: $WS（不能为根目录或 HOME）" ;; esac
    OHOS_HOME=$(canon_dir "${OHOS_HOME:-$HOME/ohos-watch}") || die "无法创建控制目录: $OHOS_HOME"
    case "$WS/" in "$OHOS_HOME"/*) die "工作目录不能覆盖控制目录: $WS" ;; esac
    case "$OHOS_HOME/" in "$WS"/*) die "控制目录不能位于工作目录内: $OHOS_HOME" ;; esac
    if [ "$USE_CACHE" -eq 1 ]; then
        CACHE=$(canon_dir "$CACHE") || die "无法创建缓存目录: $CACHE"
        case "$CACHE" in ""|"/"|"$home_real") die "不安全的缓存目录: $CACHE（不能为根目录或 HOME）" ;; esac
        [ "$CACHE" != "$WS" ] || die "缓存目录不能与工作目录相同: $CACHE"
        case "$CACHE/" in "$WS"/*) die "缓存目录不能位于工作目录内: $CACHE" ;; esac
        case "$WS/" in "$CACHE"/*) die "工作目录不能位于缓存目录内: $WS" ;; esac
    fi
}

# ─────────────────────────── main ───────────────────────────
say "${C_DIM}KirinX90 gemma-4-E2B-it 一键验收（TC01–TC05）${C_OFF}"
say "${C_DIM}工作目录 $WS  日志 $LOGDIR${C_OFF}"

write_current_run_id
valid_case_filter "$CASE_FILTER" || die "非法 --cases: $CASE_FILTER（只允许 TC01..TC05，逗号分隔）"
preflight_scan
validate_workdirs
check_base
ensure_git
if [ "$USE_CACHE" -eq 1 ]; then
    prepare_cache       # clone/更新/下权重/拼装 全在持久缓存里完成
    copy_cache_to_ws    # 清空项目目录旧仓 → 从缓存 cp -a 复制（不重新下载）
else
    clone_repos
    fetch_weights
    assemble
fi

if [ "$SKIP_TESTS" -eq 1 ]; then
    step "准备完成（--skip-tests，不跑用例）"
    say "权重与拼装产物已就绪: $PKG"
    write_result_file 0 "准备完成" "--skip-tests，不跑用例" || exit 1
    exit 0
fi
gen_configs
run_tests
if [ "$PASS" -eq 0 ] && [ "$FAIL" -eq 0 ]; then
    die "没有执行任何用例（--cases=${CASE_FILTER:-全部}）；请检查参数或设备分组"
fi
write_report

# 缓存模式：把日志挪到项目目录之外（ohos-watch/logs），这样删项目目录后主机仍能拉回日志
if [ "$USE_CACHE" -eq 1 ]; then
    SAFE_LOG=${OHOS_HOME:-$HOME/ohos-watch}/logs/$TS
    mkdir -p "$SAFE_LOG"
    cp -a "$LOGDIR/." "$SAFE_LOG/" 2>/dev/null
    LOGDIR=$SAFE_LOG
fi

# 缓存模式：成功跑完即由设备端删除项目目录（桌面用户拥有全部文件，能删干净；缓存保留）。
# 日志已移至 ohos-watch/logs 且主机随后拉回，故删除安全。失败时保留项目目录便于排查，
# 但下次跑 copy_cache_to_ws 会先清空旧仓再复制，残留不会污染下次。
if [ "$USE_CACHE" -eq 1 ] && [ "$FAIL" -eq 0 ]; then
    if rm -rf "$WS" 2>/dev/null; then
        info "已删除项目目录 $WS（缓存保留，日志在 $LOGDIR）"
    else
        warn "删除项目目录 $WS 未完全成功（下次跑会先清空再复制，不影响）"
    fi
fi

# 只有完成清理后才发布结果，host 不会与设备端 rm/日志搬迁竞争。
write_result_file || { printf '  [FAIL] 无法写入结果文件（RESULT_FILE=%s）\n' "${RESULT_FILE:-$HOME/ohos-watch/result.json}" >&2; exit 1; }

step "汇总"
printf '%s' "$RESULTS" | while IFS='|' read -r id name res detail; do
    [ -n "$id" ] && printf '  %-5s %-18s %s\n' "$id" "$name" "$res"
done
say ""
say "PASS=$PASS  FAIL=$FAIL   日志: $LOGDIR"
[ "$FAIL" -eq 0 ] && exit 0 || exit 1
