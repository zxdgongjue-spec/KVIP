# LIFetch 统一测试

唯一入口：`test_lifetch.py`。URMA、UBmem 共用 `check`、`bench`、`diagnose`，
通过 `--transport` 选择。调用仓库正式算子，不保留历史优化版本选择开关。
完整接口及日志字段见[测试设计](../../../docs/performance/lifetch-tests.md)。

## 代码结构

```text
lifetch/
  test_lifetch.py
  README.md
  support/
    workloads.py       # 配置、合成负载、真实输入及转换、轮间前态
    execution.py       # 初始化、共享资源、正式算子执行、进程管理
    correctness.py     # 数值参考、状态约束、固定检查用例
    performance.py     # 图计时、串行/融合配对、Fetch-only
    diagnostics.py     # 算法统计、阶段/逐核打点、带宽、失败现场
    reporting.py       # JSON、CSV、终端表格
```

## 准备

在 KVIP 根目录运行，使用已构建的 KVIP/KVAF 和已启动的对应 CPU service：

```bash
source /usr/local/Ascend/cann/set_env.sh
source scripts/env.sh
```

默认 `--device 0 --kvaf-root third_party/KVAF`；其他安装或设备显式指定。
URMA 和 UBmem 命令相同，但 KVAF 目录及服务必须与所选 transport 对应。

## check：正确性

```bash
python tests/operators/lifetch/test_lifetch.py check \
  --transport urma --device 4 \
  --kvaf-root /vllm-workspace/vllm-ascend/third_party/KVAF \
  --kvaf-server 127.0.0.1:28885 --timeout-seconds 600
```

默认覆盖初始化、BS1/2/4/8/16、全命中/全 miss、预算为零、跨 Q 重复/空补拉、
冷启动、冲突、LRU 候选外兜底、padding、连续多轮和非法参数。
`--suite basic --cases basic_bs1` 可筛选；`--suite contract` 不需要 NPU。
冲突/兜底/padding 的实际覆盖证据写入 `coverage.json`，不以普通用例 PASS 代替触发证据。

## bench：配对性能

```bash
python tests/operators/lifetch/test_lifetch.py bench \
  --transport urma --device 4 \
  --kvaf-root /vllm-workspace/vllm-ascend/third_party/KVAF \
  --kvaf-server 127.0.0.1:28885 \
  --batches 1,2,4,8,16 --miss-percent 3,5,10,15 \
  --warmup 4 --iterations 50 --timeout-seconds 3600
```

同一输入对比原生串行 LI/LIDU/Get 与正式融合完整图。终端只展示最终表格，
按命令的 miss、BS 顺序排列；保存 mean/p50/p99、原始样本、正确性和实际读取量。
默认合成器为内置标量参数的 `compact_builtin_v1`，无需 trace 或外部参数文件。
目标 miss 调整 hot residency；实际逐 Q miss 写入报告。check 仍使用可精确控制分支的固定 fixture。

一个 worker 共用最大 BS 的 DDR、runtime 和 HBM 参考 KV；DDR Put 一次，后续 case 不重复 Put。
构建使用运行时 shape 缓存，不按 BS/miss 编译。每组独立恢复 Index/hot/LRU，恢复及校验在计时外。
bench 不运行诊断打点或 check 的边界专项；资源准备、复用次数及墙钟成本保存在结果目录。

## diagnose：算法与时间拆解

```bash
python tests/operators/lifetch/test_lifetch.py diagnose \
  --transport urma --device 4 \
  --kvaf-root /vllm-workspace/vllm-ascend/third_party/KVAF \
  --kvaf-server 127.0.0.1:28885 \
  --batches 4 --miss-percent 10 --level 3 --iterations 3 --timeout-seconds 600
```

各等级均按“算法/KV 统计”和“时间拆解”组织：

- level 1：总需求、miss、预取/补拉/unused、读取字节、完整图及阶段时间、区间有效带宽。
- level 2：逐请求/逐 Q/逐窗口数量、活动核、Fetch 分组计数与时间。
- level 3：逐核时间线、内部步骤和等待、LI 分类细节、可用的 Fetch-only 配对。

`--stages li,resolve,update,fetch` 筛选展示，不跳过执行依赖。性能图与打点图分开采样。
URMA 合成负载支持 Fetch-only；UBmem 和真实回放仍使用完整图诊断。
`all` 执行默认 check 后，用同一次配对测试生成 bench 和 level 1 诊断，不另跑 report。

## 真实回放与旧 trace 转换

已有 schema-4 `dp*/series.json` 可直接连续回放，必须包含真实 Q、Index keys/scales、weights、query scale：

```bash
python tests/operators/lifetch/test_lifetch.py bench --input real \
  --trace-root /path/to/trace --group 10 --round-range 1:16 \
  --transport urma --device 4 --kvaf-server 127.0.0.1:28885
```

串行与融合从相同初态各自演进；完整序列重复时才恢复初态。
Q/Index 来自采集，KV 使用可校验的身份数据；此项验证算子回放，不是模型服务 TPOT。
形状从 trace 读取，不再传 synthetic 的 BS/history/miss 参数。

历史 `pid*-sample*.pt` 或之前转换出的 analysis bundle 使用同一入口转换，仅需 CPU、NumPy、PyTorch：

```bash
python tests/operators/lifetch/test_lifetch.py convert-trace \
  /vllm-workspace/vllm-ascend/experiments/kvaf/results/lifetch-inputs-dp2-bs4 \
  --output /tmp/lifetch-real-replay
```

这替代了原 `convert_trace.py` 加 `convert_replay.py` 两步命令。
输出 `capture-00000` 等独立快照和 `conversion.json`；终端显示各快照的 BS、group 和校验结果。
旧采集不能证明跨轮稳定请求身份，因此每个快照独立运行，`--round-range 1:1`，group 取转换输出：

```bash
python tests/operators/lifetch/test_lifetch.py bench --input real \
  --trace-root /tmp/lifetch-real-replay/capture-00000 --group 10 --round-range 1:1 \
  --transport urma --device 4 --kvaf-server 127.0.0.1:28885
```

每次运行结果由唯一目录保存，失败也保留已完成 case。

## 12 号机 Fixed Q4 九档配对

在现有 A5 容器中复用 CANN、KVAF `813f1750` 和 LIDU。在宿主机用 `npu-smi info` 确认可用的物理卡，容器内设置 `KVIP_A5_PHYSICAL_NPU`。启动脚本使用 ACL 映射进程设备号，串行 oracle 和融合均用当前提交、同一卡。

```bash
# 在容器内生成合成输入，直接跑九档。
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-synthetic

# G2_TRACE 是容器内已准备好的真实 G2 回放目录，如 case00002-r2-g2。
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed "$G2_TRACE"
```

覆盖 BS1、2、4、8、16、20、24、28、32，每档 cohort 0。先在同卡为九档生成新的双 GET worker 串行 TopK oracle，再逐档按串行→融合、融合→串行测量。每个计时图包含十次独立状态，整图预热四次。保留 packed 预取预算 1024、W4、rank 1024。每个调用完整校验 TopK、KV 和 Index。CPU service 使用 THP，记录实际 NUMA、UB adapter，并核对 oracle 和两臂的放置。从 `RESULT_ROOT` 下的 `packed_summary.json`、`summary.csv` 读取九档结果。需要保留原始 trace 时追加 `--keep-trace`。若容器已固定 NUMA 或 UB adapter，可传 `--cpu-numa N` 和 `--cpu-ub-device NAME`。

合成入口固定 Q4、history 131072、resident 16384、32 index heads、目标 miss 10% 和 seed 43。合成请求复用同一组算分输入，每个请求保留独立的 KV 页身份。结果标记为 `synthetic`，用于评估分核趋势。真实 G2 性能仍以回放入口的测量为准。

`packed-synthetic --dry-run` 和 `--dry-run` 分别枚举合成及 G2 的九个 oracle 和 36 个计时图。

## 末窗 Q 分工

LIFetch 在图捕获前按 bridge 和 shape 选择路径。32 AIC 下，支持的
BS1／2／4／8 默认启用末窗 Q1 和 Cold Score 调度。若 bridge 只支持
普通 Q1，则使用普通 Q1。BS16 及以上使用原生窗口，全局
`KVIP_LIFETCH_WINDOW_Q=1` 也遵守这一分流。在创建绑定前设置
`KVIP_LIFETCH_WINDOW_Q=0` 或传 `window_q=False` 可关闭 Q 优化。
Python 传 `score_reassign=False` 可单独比较普通 Q1。原有形状检查
仍以 bridge 为准，包括 131072 物理历史、16384 resident 及对应的
窗口和 Service 几何。

沿用原 A5 launcher 运行对照。`on` 显式开启末窗 Q1，`deferred_auto` 显式选择 AUTO mode 0。`off`／`native` 使用原生窗口。

```bash
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-q1-pair
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-large-q1-pair
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-large-q-policy
# 只对照原生、一波 Q2 和 AUTO
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-large-q-policy --q-policy q2 auto
# 只跑原五档，保留串行 oracle 和末窗 Q1 开关对照
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-q1-pair \
  --batch 1 --batch 2 --batch 4 --batch 8 --batch 16
```

在模式名后加 `--dry-run` 查看计划。大 batch 对照固定 BS20/24/28/32、Q4、W4、目标 miss 10% 和正常预取。固定宽度 Q1/Q2/Q4 表示每 AIV 分别处理 1/2/4 个 Q。AUTO 估计各 Q 的新增待扫 tile 数，在 64 AIV 内选择单波分工。每请求由一个 owner 汇合、去重并提交 WQE。正式脚本记录实际 kernel、检查逐 Q 完成回执和分工，把整图、阶段和 Get 对账写入 `RESULT_ROOT/summary.csv` 与 `packed_summary.json`。可选 `--keep-trace` 保留原始 profiler 文件。

### 12 号机六档 Q1 开关

```bash
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-q1-switch --dry-run
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-q1-switch
```

只跑原生 BS1、2、4、8、16、32。每档先在同一张卡生成串行 Top2048 oracle，再用同一融合二进制正反序计量 Q1 开关，合计六个 oracle 和 24 个计时图。十调用、四次预热，使用同一套 Q4、H131072/R16384、目标 miss 10%、seed 43 和原预取预算。BS1 的有效窗数为 2，其余为 4。

BS32 关闭时走原生窗口，开启时强制 MR41 固定四路 Q1，含独立末窗和两波调度的端到端影响。两条路线按实际回执校验。每完成一档即保存统计。`RESULT_ROOT/summary.csv` 和 `packed_summary.json` 报告阶段、延迟及逐请求 Get 计数。

### A5 串行、原生融合和分核优化配对

容器复用共享目录的 MR46、KVAF `813f1750` 和已构建的 LIDU。设置
`KVIP_A5_PHYSICAL_NPU` 和 `KVIP_A5_DEVICE` 指向同一块实验卡。

```bash
bash tests/operators/lifetch/run_mr46_paired_a5.sh --dry-run
bash tests/operators/lifetch/run_mr46_paired_a5.sh --batch 4 --batch 28
bash tests/operators/lifetch/run_mr46_paired_a5.sh
```

每档共用一个强串行校验 oracle，并按正序和反序计时四条路线。
BS1／2／4／8 比较串行、原生融合、末窗 Q1 和 Q1＋Cold 扩组或换组。
BS16 比较串行、原生融合、末窗 Q1 和 Q2。
BS20／24／28／32 比较串行、原生融合、独立末窗 dense Q2 和 Q4。
使用 Q4、128K history、16K resident、miss 10%、seed 43 和预取预算 1024。

`RESULT_ROOT/summary.csv` 记录计时、各阶段和 Get。
`deltas.csv` 记录候选相对串行、原生融合及适用的末窗 Q1 对照。
宽批同时报告 Threshold＋Cold＋Service 与独立 W3 的合计时间。
`--keep-trace` 保留设备 profiler 文件。

### A5 大 batch 跨版本补测

在宿主机使用 `sync_mr46_baseline_host.sh RUNNER_COMMIT [A5_ROOT]`。
同步脚本从 MR46 ref 拉取完整历史，并在共享 `third_party` 下准备按
runner 提交命名的检出目录。进入 A5 容器后，从该目录执行以下命令。

```bash
export KVIP_A5_PHYSICAL_NPU=0
export KVIP_A5_DEVICE=0
bash tests/operators/lifetch/run_mr46_baseline_a5.sh --dry-run --batch 20
bash tests/operators/lifetch/run_mr46_baseline_a5.sh --batch 20
bash tests/operators/lifetch/run_mr46_baseline_a5.sh
```

BS20／24／28／32 使用同一合成夹具和正反序两轮。五臂是 MR46 强串行、
`af52a02b` 原生融合、`be893ded` 原生融合，以及 `be893ded` 的独立
W3 dense Q2 和 Q4。runner 提交与两个测量源码提交均写入
`RESULT_ROOT/manifest.json`。提交、构建目录和正确性 oracle 各按版本固定。
`summary.csv`、`rounds.csv` 和 `deltas.csv` 记录每调用 Graph Event、分阶段
时长、正反序结果及 Get 计数。

同一 checkout 的宽批路由可通过 `--native-only` 快速验收。此模式用
`af52a02b` 对比当前 checkout 的原生融合。候选进程刻意设
`KVIP_LIFETCH_WINDOW_Q=1`，设备 profile 必须仍解析出原生三核。
全局开关只影响支持的小批末窗路线。BS16 可通过显式 Python 参数或
实验 runner 测 Q1／Q2。宽批的独立末窗须显式传
`large_window_queries_per_worker`，包括值为 0 的 AUTO。

```bash
# 容器内单档，沿用已设置的 KVIP_A5_DEVICE 和 KVIP_A5_PHYSICAL_NPU
bash tests/operators/lifetch/run_mr46_baseline_a5.sh --native-only --batch 32

# 宿主机调度四档，按空闲物理卡并行
python3 tests/operators/lifetch/run_mr46_native_parallel_host.py --container kvip-mr32-a5 --dry-run
python3 tests/operators/lifetch/run_mr46_native_parallel_host.py --container kvip-mr32-a5
```

每档两臂正反序在同一物理卡，均保留正确性 oracle、Get 回执和分阶段
计时。可加 `--include-serial` 测强串行基线。多卡复用已准备的输入和
各版本的构建，同一 BS 留在同卡。可重复传 `--container` 覆盖已运行的
多个容器，并用 `--placement PHYSICAL:NUMA:UB_DEVICE` 固定已知放置。
并行时记录每档实际 UB 和 NUMA，用独占复测确认接近验收边界的时延。

## 12 号机 Q1/W2 加倍复测

用两个独立的干净检出目录。MR35 W2 实测版本为 `a9f4fe3b`，主仓基线为 `df8ad259`。

```bash
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh q1-w2 "$Q1_CHECKOUT" "$MAIN_CHECKOUT"
```

保留 24 号机的合成输入、原生 P2 与 W2 Q4/Q2/Q1 四臂、512/128 预取预算、rank 1024、预热两次与五次计时。两轮共 64 臂，保持原矩阵的分组规则。BS20 为 5×BS4，BS24 为 3×BS8，BS32 为 2×BS16。结果放在 `results/q1-w2-card2` 下各次打印的 `Run output`。Fixed Q4 九档使用原生大 batch，按各自的计时口径解读两套结果。
