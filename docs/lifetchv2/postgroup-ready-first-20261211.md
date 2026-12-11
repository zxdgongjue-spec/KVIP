# PostGroup Ready First 变长验证

本实验只验证一个问题。固定 RR 分组后，若组内首个请求还在等待 Score，提前消费同轮已就绪的请求能否缩短整批耗时？

## 执行语义

- 默认 `rr` 和原 `second-slot-lpt` 保持独立。新策略通过 `lifetch_v2_launch_policy` 的参数 2 开启，仅用于 Prefetch OFF。原入口仍走 RR。
- 每个 Group 在每轮开始时最多提升一条请求。若仅有一行，直接执行。否则 Q0 按 RR 顺序循环探测本组本轮最前面的至多四行，命中首个所有有效 Score producer 都已发布的请求即退出。空分片无需等待。候选数量有上限，轮询次数取决于 Score 的进度。
- Q0 把选中行的相对位置写到原队首的 postState 第 4 号缓存行（从 0 开始）。四个 Q 的状态占 0～3，Pack 使用 20、24、28。捕获的 reset_ready 在每次执行前清零全部 29 行。Q1～Q3 使用相同的发布结果，所有 lane 对私有行表做相同的稳定前移，并保留原始逐行 Score Ready 校验。
- 例如 G0 原顺序为 R1、R5、R9、R13。若 R1 尚未就绪且 R5 已就绪，则执行 R5、R1、R9、R13。所有权、Jetty、WQE 窗口、最终 Drain 与 Commit 协议保持不变。不会跨组或跨轮移动请求。
- 首行已就绪时仍有额外探测及一次决定发布。该路径也可能使先到的 Q 等待 Q0。若所有组都没有队首阻塞，预计收益有限，可能回退。后续槽位的等待和组间负载不均仍然存在。

## 运行

使用已配置 CANN、torch_npu、同版本本地 LIDU OPP 和已有 KVAF 服务的工作树。下列三个变量指向空闲设备编号、KVAF 工作树和已运行的服务地址。脚本不管理服务。每次运行创建独立临时目录。首次执行会按源码和工具链构建缓存，四次测量共用同一 bridge。

```bash
python3 tests/operators/lifetch/experiments/run_ready_first_ab.py \
  --device "$DEVICE" --kvaf-root "$KVAF" --kvaf-server "$SERVER" \
  --batch 16 --bpr 16 --miss 20 --abba
```

可选 BS8/16/24/28/32。默认 BPR 等于 BS。建议先验证 BS16/BPR16，再验证 BS32/BPR16 的两轮场景。可通过 `--lengths` 指定一组逗号分隔的变长输入，或用 `--dry-run` 检查命令。验证脚本只跑变长，默认每四行依次使用 128K、32K、64K、48K，按轮重复。PostAIV16、Q4、History 131072、Resident 16384、Index Heads 32、Seed 44、Prefetch 0、Block Select B1 OFF、Warmup 4、Iterations 20。默认跑 RR 和 ready-first 各一次，加 `--abba` 后反序重复。

## 如何判断结果

先检查 PAIR_PASS。它表示各次正确性通过且 bridge、Score、TopK 有序 ID、Miss 数与长度一致。性能以 pair.json 的 mean_us、p50_us、p90_us、p99_us 为准。P50_reduction 为正代表耗时下降。比较两种运行顺序，单次波动不能证明加速。

last_post_ticks、last_commit_ticks、cq_tail_ticks、promotions 和 group_rows 来自额外诊断执行。promotions 为空表示这次诊断没有换序。图回放会重新采样就绪状态，不能用一条诊断推断 20 次测量的命中率。诊断与性能数据使用不同单位。

ready-first 的 PostTrace 第 14 号 word 表示组内实际执行槽位，从 1 开始。诊断校验四个 Q 顺序一致、稳定前移且未跨轮。v2_timeline.json 的 rows 仍按请求 ID 排列。优先看 previous_request、queue_by_q 和 dispatch_by_q。prior_post_overlap 表示最快 lane 比上一行最晚 PostDone 提早多少 ticks。汇总 queue 在合法重叠时截到首个 lane 开始时间。
