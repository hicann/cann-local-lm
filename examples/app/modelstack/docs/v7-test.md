# infiniLLM推理器 v7 联调

基线 1c101d84fa474f21b5d8b32d949847604d7ea062。仅使用成品引擎。
在 modelstack 根目录、已配置 DevEco Studio 的终端执行下列命令。先按任务书校验归档清单和所有文件。

```powershell
$engine = $env:MODELDOCK_V7_ENGINE
if (-not $engine) { throw 'Set MODELDOCK_V7_ENGINE to the archived engine directory' }
python scripts/v7.py $engine
ohpm.bat install
hvigorw.bat --mode module -p module=entry@default -p product=default -p buildMode=debug assembleHap --no-daemon
python scripts/v7.py $engine --hap entry/build/default/outputs/default/entry-default-unsigned.hap
```

若 Windows SDK 的 Clang 资源指向 WSL，可将 `DOCK_RESOURCE` 设为本地 LLVM 18 资源目录，目录下应包含 include。正常 SDK 不设置此变量。
Debug 可设置 MODELDOCK_DEBUG_ENGINE 指向成品文件，同时给 v7.py 传 --debug-engine 同一路径，重新构建并使用相同参数验包。切回 v7 时清除该变量并重新执行默认同步。Release 使用 buildMode=release，CMake 固定校验 v7 的两个 SHA256。切换成品时执行 clean 后重建。签名材料不入库。

```sh
sh scripts/test-host.sh
g++ -std=c++17 scripts/test-soc.cpp -o /tmp/test-soc
/tmp/test-soc /path/to/deliverables-v7/*-AR/*.omc
```

仅使用 QXS 和 MOR。使用前分别将经确认的 HDC 序列号设置到环境变量 MODELDOCK_QXS_SERIAL 和 MODELDOCK_MOR_SERIAL。安装签名 Debug HAP 后，在应用 files/models 下放入原样展开的目录。设备用户 100 的 files 位于 /data/app/el2/100/base/com.hm_cannlocal.modelservicemgr/haps/entry/files。
每轮先 force-stop。仅异平台目录时 scan,negative 应得到 0 个注册项，六包混放时应得到 3 个注册项。逐一核对 negative_load、实际路径与平台，不能只看计数。
图片使用 minicpm-bench/qa 的 red.png 和 blue.png，放在 files 下。

```powershell
$id=$env:MODELDOCK_QXS_SERIAL
if (-not $id) { throw 'Set MODELDOCK_QXS_SERIAL first' }
$b='com.hm_cannlocal.modelservicemgr'
hdc -t $id shell "aa force-stop $b;aa start -a EntryAbility -b $b --ps dockTest scan,negative"
hdc -t $id shell 'hilog -x -T DockTest,DockSoc,ModelStore'
hdc -t $id shell "aa force-stop $b;aa start -a EntryAbility -b $b --ps dockTest text,cancel,retry,reload --ps model MiniCPM5-1B --ps maxTokens 24"
hdc -t $id shell 'hilog -x -T DockTest,DLSA,AuthService'
hdc -t $id shell "aa force-stop $b;aa start -a EntryAbility -b $b --ps dockTest image --ps model V4.7 --ps image /data/storage/el2/base/haps/entry/files/red.png"
```

## 2026-12-19 研发机复测

原始系统环境下应用六包均被 DLLite 拒绝，申请应用的 mlkit.npu_memory 能力时应核实 ultra_large 档位。研发机系统客户端库由用户要求移除后未重启，结果只适用于当前环境，不能代表正常系统授权。原件在各自 Download 下另有备份，两个机型版本不同。scripts/direct-control.cpp 只用于异常对照。

|设备|包|正式服务文本、取消、重试、重载|本机列表与选模器|异平台扫描与直接加载|
|---|---|---|---|---|
|QXS|5-1B|通过|通过|排除 CHS|
|QXS|5-2B|通过|通过|排除 CHS|
|QXS|V4.7|通过，红蓝图均正确|通过|排除 CHS|
|MOR|5-1B|通过|通过|排除 CPro|
|MOR|5-2B|加载时 OOM_KILLER|列表可见，未完成选择|排除 CPro|
|MOR|V4.7|通过，红蓝图均正确|通过|排除 CPro|

证据目录内 q、m 分别为 QXS 和 MOR。正式服务日志 q-v2.txt、q-v2full.txt、m-v2.txt，蓝图另见 q-blue.txt、m-blue.txt。
异平台独占与混放分别见 *foreign.log、*mix.log 和对应 .dirs。HTTP 抽查见 *-http-*.json。选模节点与操作前后树的文件名记录在 actions.jsonl，设备序列号为文件前缀。MOR 2B 单独测试见 m2-single.mem、m2-single-kill.txt。MemAvailable 从 11444224 kB 降到约 1 GiB，未确认单份常驻，避免无保护重试。调试应用访问共享模型目录返回 EACCES，未保留临时实验路径。备份与系统变更不属于应用代码。

控件树复测按实际页面执行以下操作。先创建独立的证据目录，确保设备侧 /data/local/tmp/md7_1219 已存在。q 对应 QXS，m 对应 MOR。先停止旧模型以免同时加载超过内存。不要复用历史坐标。

```sh
python scripts/device-tree.py D:/evidence q initial 我的模型 list
python scripts/device-tree.py D:/evidence q beforeLoad CPro-MiniCPM5-1B-AR/加载运行 loaded 5
python scripts/device-tree.py D:/evidence q beforeChat 开始对话 chat
python scripts/device-tree.py D:/evidence q beforePicker 选择模型 picker
python scripts/device-tree.py D:/evidence q beforePick picker:CPro-MiniCPM5-1B-AR selected
```

TODO 核实获批签名后的内存额度与共享权重目录权限，复测 MOR 2B。Qwen4/MTP3 和其他产品扩展留待后续。
