# LIFetchV2 NextGen 的 B1 候选筛选

B1 在 Kth 确定后只读一遍完整分数，把全局 GT/EQ 排序放到短候选表上做。
默认关闭。没有在本次开发环境完成 CANN 编译、A5 正确性和净收益验证。
代码以 `main-nextgen@01d85b6c` 为基线，沿用 [B1 交接文档](nextgen-block-select-b1-handover-20261210.md) 的语义约束。

## 性能问题和可验证假设

历史 49var 的 18 组工况等权均值为原生融合 188.82 μs、旧 NextGen 217.15 μs。
两者的 TopK 实现当时相同。28.33 μs 是旧版本的端到端差距，尚未分解到 GT/EQ。

R3 归档的 BS8、Q4、128K、miss 10% 下，32 条 lane 的四项 P50 为
268、19,649、1,297、132 ticks。第二项占四项 P50 之和的 92.05%。
`PostTrace` 的第 9 至 12 号字段（从 0 开始）经过 `v2_bench.py` 的
`q[9:13]` 输出到 `topk_detail_ticks`，依次为 Load、Select、Merge、Write。
Select 覆盖整个 `LiTopKVF`，含直方图、求 Kth、筛选、可选 Value Gather 和计时栅栏。
本次只改筛选。当前基线没有 `topk_kth_stage_ticks`，不据此推算子阶段占比。

## 数据流和正确性

1. `ScoreTopK` 延用原有 16,384 分块、双缓冲、补零、ChunkMax 和 KeepPrevious。
   `LiTopKVF` 沿用原有高低字节直方图和 Kth。非对齐原始尾块仍由原调用方补到 256 的倍数。
2. `PackB1Candidates` 每次载入 128 个 uint16 分数，同时比较 GE 和 EQ。
   保留 GE，把 EQ 的局部索引加上 0x8000。最大局部索引为 18,431，低 15 位足够。
   只在索引上加标记，0 和 65535 两个分数均可作为阈值。
3. 单条写流结束后用 V→S 事件读取 AR 字节数，按 uint16 换算为 M。
   这里沿用仓库 LIDU 中按 AR 字节数计数的用法。实际 CANN 9.2.1 的 AR 读数、
   尾向量掩码与指令生成仍需在设备上验证。两个 VF 各自在写入前清 AR，
   每条流只收尾一次，并在写后设置向量存储到加载的屏障。
4. `PartitionB1Candidates` 先输出无标记项，再输出去掉标记的相等项。
   两遍都在同一输出流中稳定压缩，尾向量按 M 屏蔽。输入顺序和每个类别内部顺序均保留。
   例如阈值为 7、输入为 [7, 9, 7, 8]、取 3 项时，候选位置按 GT、EQ 分别为
   [1, 3]、[0, 2]，取前 3 项得到 [1, 3, 0]。直接截断 GE 会丢掉索引 3。
5. 每次调用用新的局部视图。单块 Cast、多块首轮 Cast、Value Gather 及后续历史索引
   Gather 均读取该轮选中的区域。历史项仍处于合并输入的前 2,048 个位置。
   任一轮与原路径得到相同的有序前 K 项，则下一轮的历史值和索引也相同。

## UB 和回退

按 `GetGatherTmpBufferSize<uint16_t, 3>` 及 `InitBuffers`，共享区为
`(2048 + 3*256 + 64)*4 + (2048 + 16384)*2 = 48384` 字节。
其中前 11,520 字节用于历史索引、直方图、桶和 Kth。剩余 36,864 字节容纳 18,432 个 uint16。
没有增加 TPipe 分配、全局内存、参数或 ABI 字段。

- 仅在 K=2048、N 为 256 的倍数且 8192 ≤ N ≤ 18432 时尝试。N 是包含历史前缀的对齐长度。
- 第一遍最多写 N 个索引，全部分数相等也能容纳。
- AR 为奇数、负数或 M 不在 [2048,4096] 时，以未改动的分数和 Kth 重跑原 GT/EQ。
  高密度同分可能多付一遍扫描成本。范围检查无法检测范围内的错误计数。
- 快路径读区为 [0, Align(M,128))，写区为 [4096,4096+M)，二者互不覆盖。
  每轮结束后恢复使用持久缓冲区的基址。4096 是初始工程阈值，尚未通过调优确认。

例如 N=18432、M=2048 时，原 GT/EQ 共做 288 次 128 元素的分数载入和 288 次 Squeeze。
B1 做 144 次分数载入，另有 32 次短表载入，总计 176 次 Squeeze。
增加了标记运算、候选表写入和一次 V→S 同步。指令次数变化不能直接换算成耗时收益。

## 验证与使用

常规构建由 `KVIP_LIFETCHV2_BLOCK_SELECT_B1=1` 开启，设为 `0` 或取消设置恢复原路径。
Python 构建缓存键包含该选项。直接使用 CMake 时传 `-DKVIP_LIFETCHV2_BLOCK_SELECT_B1=ON`。
已加载的桥接库不会被环境变量热切换。KVAF、Prefetch、Planner、PostGroup 和原生 main 均不需要变更。

在仓库根目录执行主机测试。该测试用标量模拟向量指令，直接编译 B1 辅助函数。
它覆盖候选边界、同分优先级、尾部掩码、无效计数、多块历史重放和 1M 合成输入。
回退时用参考结果继续重放，未模拟原生硬件回退指令，也未在主机上执行整个设备算子。

```bash
VF=csrc/operators/lifetchv2/op_kernel/score/attention/lightning_indexer/op_kernel/arch35/vf/common
TEST=tests/operators/lifetch/experiments/lifetchv2_block_select_b1_test.cpp
OUT=$(mktemp -d)
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$VF" "$TEST" -o "$OUT/b1" && "$OUT/b1"
```

主机普通构建、ASan 和 UBSan 均通过，快路径 1351 次，回退 318 次。
当前环境不支持 LeakSanitizer，地址检查运行时关闭了泄漏检测。
已有契约测试 4/4、Prefetch 主机测试、Weighted Score 和 PostGroup LPT 测试通过。

### A5 变长对测

在已配置 CANN、torch_npu、LIDU 及外部 KVAF 依赖的测试机使用原有服务。
下列参数从当前测试机取得，不更换服务、端口、设备或 KVAF 版本。输出路径必须为新目录。

```bash
python3 tests/operators/lifetch/experiments/run_block_select_b1.py \
  --matrix r4 --device "$DEVICE" --kvaf-root "$KVAF_ROOT" --kvaf-server "$SERVER" \
  --output "/tmp/lifetchv2-b1-r4-$(date +%Y%m%d-%H%M%S)"
```

| --matrix | 输入 | BPR | 目标 miss |
| --- | --- | --- | --- |
| r4 | BS8，128K/64K/32K/16K 重复两次 | 8 | 10% |
| large | BS16/24/28/32，重复同一长短组合 | 8 | 5%、10%、20% |
| 49var | 固定 49 条请求，原顺序 6 组 | 9 | 5%、10%、20% |

49var 从提交 `ea748408` 只读加载原 CSV。缺少历史对象时可传 `--dataset` 指向原文件。
脚本校验 SHA256。固定 Q4、32 heads、resident 16384、Post AIV 16、RR、seed 43、
Prefetch OFF、URMA、warmup 4、iterations 20。每组分别执行 OFF→ON、ON→OFF。
每个顺序的 `delta.json` 给出 off、on、saved，正值表示节省。两轮都应保留。

- 校验 PASS、构建选项、不同桥接库哈希、有效分数哈希、逐请求逐 Q 的有序 TopK ID 哈希、实际去重 miss 数。
  哈希来自计时结束后的输出。设备测试若不满足上述条件，脚本停止。
- Select 按长度统计各 Q 的 P50/P90，TopK 按请求统计跨度，单位 ticks。
  二者来自额外诊断回放。单次诊断的分位数只说明本批次分布。
- 以无插桩图的 fused mean、P50、P90（μs）判断净收益。两种顺序都要检查。
  短输入、同分密集场景还应关注回退成本。若出现有序 ID 差异、超时或净回退，保留 OFF。
- 这个脚本隔离 NextGen 内部 B1 的增量。要判断是否超过原生 LIFetchV2，还需与同环境
  `main` 融合路径配对。报告中的 `native_chain` 是串行参照，不能用于这项判断。
