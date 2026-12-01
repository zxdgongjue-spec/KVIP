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

在现有 A5 容器中复用 CANN、主仓 KVAF `54b5fd0b` 和已构建的 LIDU。默认读取仓库内的 `third_party/KVAF` 和 `csrc/operators/lidu`，可通过 `KVIP_KVAF_ROOT` 和 `KVIP_LIDU_ROOT` 指定共享目录。选择历史测试 SDK `813f1750` 时，同一轮的各臂仍使用同一 SDK，实际版本写入结果。用 `KVIP_A5_PHYSICAL_NPU` 选择物理卡，脚本通过 ACL 映射设备号。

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

LIFetch 在图捕获前检查 bridge 和输入形状。同步自 MR46 `72c41919` 的默认路径如下。

- **BS1／2** 在支持的 fixed-Q4 输入上使用末窗四路 Q1，Cold Score 的 MIX 组数分别由 8 增至 16、16 增至 32，缩短每个生产组扫描的 history。
- **BS4／8** 使用末窗四路 Q1。Cold Score 在 W2／W3 重新分配部分分片，避开前一窗仍在执行轮值 Service 的生产组。末窗各 Q 独立排名，仍由同一个请求 owner 汇合、去重和提交预取。
- **BS16 及以上** 默认使用原生融合。大 batch 的末窗 TopK 和预取仍按请求就绪推进。全局开关 `KVIP_LIFETCH_WINDOW_Q=1` 保持原生默认，独立末窗实验通过显式模式选择。

Cold Score 重分配要求 bridge 支持对应形状，包括 131072 物理 history、16384 resident 和固定的 Service 分组。只支持普通 Q1 的旧 bridge 可回退到普通 Q1。设置 `KVIP_LIFETCH_WINDOW_Q=0` 或 `window_q=False` 可选原生窗口路径。Python 绑定的 `score_reassign=False` 可保留普通 Q1 对照。

公共入口仍为 `test_lifetch.py`。原 A5 launcher 的 `packed-synthetic` 使用当前默认策略，`packed-q1-pair` 的 `on` 显式测试普通 Q1（含 BS16），`off` 和宽批的 `native` 显式测试原生窗口。更换此版本时需用同一提交重建 host bridge 和设备算子，再重新捕获 Graph。

```bash
# 查看完整配对计划，或在现有 A5 容器内执行九档。
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-full --dry-run
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-full

# 在现有 A5 容器内配对串行和默认融合，支持全部九档。
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-synthetic

# 支持只选择目标 batch。
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-synthetic --batch 4 --batch 28

# 保留普通 Q1 和显式宽批策略的实验入口。
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-q1-pair
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-large-q1-pair
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-large-q-policy
```

在模式名后加 `--dry-run` 查看计划。大 batch 对照固定 BS20／24／28／32、Q4、W4、目标 miss 10% 和正常预取。固定宽度 Q1／Q2／Q4 表示每 AIV 分别处理 1／2／4 个 Q。可用 `--q-policy q2` 只比较原生和固定 Q2，也可显式选择 `auto`。正式脚本记录实际 kernel、检查逐 Q 完成回执和分工，把整图、阶段和 Get 对账写入 `RESULT_ROOT/summary.csv` 与 `packed_summary.json`。可选 `--keep-trace` 保留原始 profiler 文件。

### A5 主仓阶段快测

`packed-main-quick` 固定主仓基线 `17a37539`，从本地 Git 对象离线检出。默认测 BS1／8，同卡执行正反序，共 8 张计时图和 4 份串行正确性参考。两臂使用相同的 Q4、128K history、16K resident、miss 10% 和预取预算 1024。每图十次独立调用、预热四次。

```bash
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-main-quick --dry-run
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-main-quick
# BS8 分别对比两个中间版本和完整优化
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-main-quick --batch 8 --isolate
```

| 对照主仓 `main_native` | 候选路径的变更 |
|---|---|
| `candidate_native` | 使用 Fixed Q4 Score 分核，末窗仍逐 Q 更新 Top2048 |
| `last_q1` | 沿用 Fixed Q4 Score 分核，末窗由四个 AIV 按 Q 并行更新 Top2048，再由 owner 汇合 |
| `last_q1_cold` | 在 Q1 路径上启用 Cold 扩组或分片重排 |

报告同时比较 `candidate_native → last_q1` 的末窗 Q1 增量，以及 `last_q1 → last_q1_cold` 的 Cold 分核增量。后一组在 Hot 阶段初始化 Cold 分组的就绪标记，这部分开销计入 Hot Score。

`stages.csv` 和 `gains.md` 给出 Hot、Resident Threshold、Cold＋Service（含末窗 Top2048 与预取提交）、Terminal、图空档与 KV ready 的耗时对照。`summary.csv` 和 `rounds.csv` 保存正反序耗时和 Get 次数。追加 `--batch 16` 可测原生对照。宽批使用下方支持该形状的 `af52a02b` 基线。

### A5 九档全量复跑

`packed-full` 使用同一卡、同一输入和正反序双 block 执行 64 张计时图及 13 份串行 oracle。BS1／2／4／8 测串行、候选原生、普通 Q1 和默认 Q1＋Cold。BS16 测串行、候选原生和显式 Q1／Q2。BS20／24／28／32 测串行、`af52a02b` 原生和候选原生。宽批使用 `af52a02b` 作为支持这些形状的基线，集成前的 `main` 仅支持 BS1–16。可重复传 `--batch` 筛选。追加 `--include-deferred` 一起复测宽批延后末窗 dense Q2 和 Q4，共 80 张计时图。各版本复用同一测试 harness，分别在结果目录的独立构建目录编译。基线从当前 Git 对象库离线检出。

完成的档位持续写入同一份 `gains.md`。同目录的 `summary.csv` 和 `rounds.csv` 保存各臂及正反序耗时、阶段和 Get 计数，`deltas.csv` 保存各对照收益，`manifest.json` 保存提交、用例计划和完成进度。

### A5 收益总表

延迟为 KV ready 每调用均值（µs），收益为基线延迟降幅，正值更快。「对串行」用 `be893ded` 的同轮配对，每档取当前默认策略对应的臂。「对原生」在 BS1–8 用同轮 MR46 原生作基线，在 BS20–32 用单独复测的 `af52a02b` 原生对 `bbe9cd60` 原生。主对照使用 Q4、128K history、16K resident、miss 10%、32 heads、请求 W4、预取预算和排名起点 1024、seed 43。双 block 正反序，每图十次独立调用，预热四次，表中已完成的臂均通过校验。

| BS | 默认路径 | 同轮串行→默认 | 对串行 | 原生基线→候选 | 对原生 | 同轮其他候选 | 宽批 Get/调用 | 历史 A5-12 · Fixed 对串行／Q1 对 OFF／Q1 对串行¹ | 历史 A5-24 · 组合对 P2/Q4² |
|---:|---|---:|---:|---:|---:|---|---:|---|---|
| 1 | Q1＋Cold | 268.11→135.03 | **+49.64%** | 188.35→135.03 | **+28.31%** | Q1 145.78 | — | +28.36%／+22.39%／+44.38% | miss 5% +46.61%，15% +39.62% |
| 2 | Q1＋Cold | 273.35→211.07 | **+22.78%** | 240.55→211.07 | **+12.26%** | Q1 215.11 | — | +11.82%／+11.28%／+21.74% | — |
| 4 | Q1＋Cold | 288.74→226.36 | **+21.60%** | 254.09→226.36 | **+10.91%** | Q1 230.55 | — | +18.73%／+9.23%／+24.78% | miss 5% +13.66%，15% +13.01% |
| 8 | Q1＋Cold | 306.93→257.73 | **+16.03%** | 279.43→257.73 | **+7.77%** | Q1 259.33 | — | +9.08%／+8.52%／+16.10% | — |
| 16 | 原生 | 357.07→328.56 | **+7.98%** | — | — | Q1 339.95／Q2 354.63 | — | +8.72%／−6.69%／+1.59% | — |
| 20 | 原生 | 440.23→414.65 | +5.81% | 412.58→413.37 | −0.19% | 延后 dense Q2 453.71／Q4 439.95 | 720 | +5.80%／—／— | — |
| 24 | 原生 | 456.13→458.18 | −0.45% | 453.09→453.35 | −0.06% | 延后 dense Q2 488.32／Q4 491.99 | 864 | +2.13%／—／— | — |
| 28 | 原生 | 481.76→523.61 | −8.69% | 531.46→528.59 | +0.54% | 延后 dense Q2 545.78／Q4 567.73 | 1008 | −8.20%／—／— | — |
| 32 | 原生 | 498.82→592.22 | −18.72% | 593.88→599.33 | −0.92% | 延后 dense Q2 615.77／Q4 630.05 | 1152 | −19.54%／—／— | — |

¹ A5-12 历史数据来自卡 2 的 `packed-window-q1-card2.Sxnkae`。历史 Q1 对串行由同轮不同计时块计算，供趋势参考。 [Fixed Q4 和末窗 Q1 实验](https://gitcode.com/CacheOS/KVIP/merge_requests/39)

² A5-24 历史四路拆解来自 `fixed-q4-combo.uowgbeap`，保留 512/request、128/window 的预取预算。表中仅在原试验的 miss 5% 和 15% 条件下对比两臂。 [Fixed Score 与末窗 Q1 四路对照](https://gitcode.com/CacheOS/KVIP/merge_requests/40)

九档主试验标识 `mr46-paired-card0.zojqp4dh`，宽批原生复测标识 `mr46-native-parallel._lesc37p`。这些数据来自集成前的 A5，main 候选的真机结果待复跑。
