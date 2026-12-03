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

仅含 BS1–16 的合成运行共用最大 BS 的 DDR、runtime 和 HBM 参考 KV，DDR Put 一次。
包含 BS20／24／28／32 的运行按 case 独立准备 KVAF 资源，宽批要求 URMA、32 AIC 和 32 Index heads。
构建使用运行时 shape 缓存，不按 BS/miss 编译。每组独立恢复 Index/hot/LRU，恢复及校验在计时外。
bench 不运行诊断打点或 check 的边界专项；资源准备、复用次数及墙钟成本保存在结果目录。

### A5 九档合成用例

在现有容器和共享仓库中使用原有 KVAF 服务。下面的命令需要已加载 CANN 环境。
若复用另一目录的 LIDU 构建，先设置 `KVIP_LIDU_ROOT` 并导出扩展和自定义 OPP 路径。

```bash
lidu_dir=${KVIP_LIDU_ROOT:-csrc/operators/lidu}
export PYTHONPATH="$lidu_dir/torch_extension${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_CUSTOM_OPP_PATH="$lidu_dir/_custom_opp/vendors/customize${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

KVIP_LIFETCH_WINDOW_Q=1 python tests/operators/lifetch/test_lifetch.py bench \
  --transport urma --device "${KVIP_A5_DEVICE:-0}" \
  --kvaf-root "${KVIP_KVAF_ROOT:-third_party/KVAF}" --kvaf-server "$KVAF_SERVER" \
  --batches 1,2,4,8,16,20,24,28,32 --queries 4 \
  --history 131072 --resident 16384 --index-heads 32 --miss-percent 10 --seed 43 \
  --intermediate-fetches 4 --prefetch-tokens 1024 --prefetch-rank-start 1024 \
  --warmup 4 --iterations 10 --timeout-seconds 3600
```

`KVIP_A5_DEVICE` 为容器内可见的设备编号，`KVAF_SERVER` 为已运行服务的地址。
`KVIP_LIFETCH_WINDOW_Q=1` 选择支持形状的 BS1／2／4／8 默认 Q1＋Cold 路径。
改为 `=0` 可测同版原生窗口。BS16 和宽批在两种开关设置下均使用原生窗口。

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

### A5 BS16／BS32 融合算子 msprof 轨迹

在共享仓库的 MR50 checkout 内，使用 MR49 算子源码和已加载的 CANN、KVAF 环境。
默认采集 BS16 和 BS32，固定 Q4、128K、resident 16K、miss 10%、seed 43、W4 和预取预算 1024。
`--fused-only` 只执行已校验的融合图回放，使用合成输入参考校验 TopK、KV 和 Index。
默认模式还执行一次同输入的串行图回放，需要已构建的 LIDU。

```bash
bash tests/operators/lifetch/run_mr49_msprof_a5.sh --fused-only --dry-run
bash tests/operators/lifetch/run_mr49_msprof_a5.sh --auto --jobs 2 --fused-only --local-kvaf
```

可重复传 `--batch` 并按指定顺序采集，原 BS20 用例可用 `--batch 20`。
自动模式使用容器内的 `npu-smi info` 确认无进程，再用 ACL 校验可见编号和至少 32 AIC／64 AIV。
按物理卡配独立进程和临时 KVAF 服务。有两张空闲卡时并行采集，有一张时顺序执行。
若容器无法执行 `npu-smi`，由宿主机定期运行 `LC_ALL=C npu-smi info`，成功后原子替换共享文件。
向容器传入 `KVIP_A5_NPU_STATUS_FILE` 指定该文件。调度器在选卡和分配前检查快照时效，
超过 20 秒的快照不可用于启动新用例，容器内仍由 ACL 校验可见性和核数。

默认采集脚本在 `KVIP_A5_DEVICE` 未设置时自动选卡。显式 `--auto` 优先于该环境变量。
使用同一个外部 `KVAF_SERVER` 时按单卡执行。自动模式的 `summary.tsv` 列出每档卡号、状态、日志和时间线路径。
自动模式用 `KVIP_A5_TRACE_TIMEOUT` 限制每档的完整采集，默认 1800 秒。超时会清理该档进程组，并在汇总中记录状态码 124。
并行采集用于分析各自的执行链路，跨卡耗时可受共享 CPU 和网络带宽影响。
BS16 的融合阶段依次为 Hot、Resident Threshold、Cold＋Service 和 Terminal。
BS32 合并 Threshold、Cold Score 和窗口 Service，轨迹包含 Hot、LI23 和宽批 Terminal。

用 `--business-trace` 采 BS16／32 的逐核源码区间。该选项只跑融合链，并为当前源码单独构建并缓存
`KVIP_STAGE_TRACE=ON` 的 bridge。准备阶段和 eager 校验使用空记录指针，只有标记回放写入 per-core 记录。
完成后打开各档根目录下的 `lifetch_business_trace.json`。原始 msprof 仍在 `timelines.txt` 中。
业务图按校准的设备计数器渲染，MTE／VF 为源码区间，可能包含既有等待。
如容器中没有 KVAF 服务，追加 `--local-kvaf`。脚本使用所选 KVAF 构建的
`build-cpu/runtime/kvaf_cpu_service`，每档在本容器的临时端口启动服务，结束时退出，日志保存在该档的 `kvaf_cpu.log`。
需要复用已验证的 CPU／URMA 位置时，可设置 `KVIP_KVAF_CPU_LIST` 和 `KVIP_KVAF_UB_DEVICE`。
打开对应 BS 目录中 `timelines.txt` 列出的 `msprof_*.json`，搜索 `LIFETCH_BS*_SERIAL_REPLAY`
和 `LIFETCH_BS*_FUSED_REPLAY`。原始轨迹保留 DDR Put 等准备阶段，业务回放由这两个 MSTX 区间标识。
用 Perfetto 打开原始 JSON。采集请求 task-block 与 PipeUtilization，用于分析 AIC／AIV 活动和流水利用率。
正确性回执在 `miss10/case-b*/report.json`，融合回放回执在对应 `fused/path_result.json`。

### BS32 串行、原生融合与 Q＋K2 融合同卡对照

默认 BS32、Q4、H128K、resident 16K、miss 10%、seed 43、四窗，预取预算和 rank 起点均为 1024。
串行执行 QuantLightningIndexer、LIDU Prepare 和 KVAF BatchGet。原生融合关闭两项候选开关。
候选在同一请求的 Cold 窗之间保留 Q 的 L1 槽，并给下一窗第二块 256-token K 的提前搬入独立就绪事件。
两路融合沿用原分核、阈值、窗口顺序、预取规则和 Terminal。

容器中加载 CANN，设置 `KVIP_A5_DEVICE` 为同一张空闲卡的容器可见编号，
`KVIP_KVAF_ROOT` 为已构建的 KVAF checkout，`KVIP_LIDU_ROOT` 为已构建的 LIDU 目录。
已有 `KVAF_SERVER` 时复用。没有时启动临时 KVAF CPU 服务。

```bash
runner="$PWD/tests/operators/lifetch/run_bs32_qk_pipeline_a5.sh"
bash "$runner" --serial-compare --dry-run
bash "$runner" --serial-compare
bash "$runner" --serial-compare --trace
```

宿主机可以用 `run_bs32_qk_pipeline_host.sh --serial-compare` 同步共享 checkout 并进入运行中的容器。
加 `--trace` 执行单独的采集。`KVIP_A5_REPO`、`KVIP_A5_CONTAINER`、`KVIP_A5_RESULTS` 可覆盖默认位置。
已有固定 checkout 时可加 `--skip-sync`，用 `KVIP_A5_REVISION` 校验完整提交号。

计时正反序执行，四调用／图、两图预热、五图计时，每臂两轮。`AB_ROOT/summary.csv` 含每臂的
KV ready p50、串行三段或融合 Hot／LI23／Terminal，以及 W0–W3 预取、最终和总 Get。
`summary.json` 保留分轮样本和逐请求记录。三臂验证 TopK／KV／Index。两条融合臂逐请求逐窗预取和最终 Get
须一致，串行只与串行自己的重复对账。任一对账失败仍保留原始结果，收益比值留空。

`--trace` 给三臂各采一次原始 msprof，两条融合臂额外导出 `lifetch_business_trace.json`。
在 `summary.json` 的 `legs` 找 `timelines`、`pmu_csv` 与 `trace`。融合 trace 的 `stages.diagnostics`
保留逐请求逐窗 Score、采样 credit 等待、TopK 和门铃，以及逐 Q 最终门铃到最后 CQ 和预取 CQ 汇合。
只有可唯一归属的 LI23 才汇总 `op_summary` 的 MAC／MTE2／FIXP，其他情况用状态与原始 CSV 表示。
源码打点的 Score 和 credit 区间含准备、回收及抽样，性能比较以独立无业务打点的图事件为准。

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
