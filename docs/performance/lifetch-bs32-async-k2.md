# BS32 Cold QK 的 L1 留驻与 K2 异步就绪

本实验分支固定在 MR49 宽批融合的 `f06808ce` 采集基线。默认构建采用原生路线。BS32、Q4、32 heads、无 helper 的 Cold owner 可按请求复用首个非空窗装入的 Q。该优化只作用于 AIC，并检查整个 Query 刚好占一个 128 行 tile。

在满足原有 bank 重叠约束且下窗有至少四个 tile 时，owner 在本窗尾部装入下一窗首块 K。下一窗的首条 MMAD 提交后，从下一 L1 槽提交第二块 K，将 DMA 完成发布到独立的 MTE2→MTE1 事件。第三个 tile 读取第二块 K 前才等待。已有三槽 K ring、128³ MMAD、AIV bank credit、TopK、WQE 和 Terminal 路由均沿用原宽批协议。预计数据形状命中失败时，普通的装载路径回收已预留的槽后接管。

| A5 路线 | KVIP_WIDE_Q_RESIDENT | KVIP_WIDE_ASYNC_K2 |
|---|---:|---:|
| native | 0 | 0 |
| q-resident | 1 | 0 |
| q-k2 | 1 | 1 |

构建入口将选项放入缓存键。原生、一项和两项优化分别构建。K2 依赖 Q 留驻。

## 仿真证据

Ascend950PR CANN 9.1 短探针使用 1 AIC＋2 AIV，Q4、32 heads、FP8、resident 4096、L2 关闭。各臂的 Score 和分类数据一致，并检查窗口进度。下表为 MIX 组指令跨度。

| 仿真 | 原生 | Q 留驻 | Q 留驻＋只预装 K1 | Q 留驻＋K1/K2 独立就绪 |
|---|---:|---:|---:|---:|
| H5632，每窗 4 tile | 13.963 µs | 13.324 µs | 13.631 µs | **13.186 µs** |
| H7168，每窗 8 tile | — | 19.073 µs | 18.437 µs | **17.250 µs** |

H7168 的 K2 候选较只预装 K1 缩短 6.44%，较 Q 留驻缩短 9.56%。原始指令日志核对了 W2、W3 中第二个 tile 的 L1→L0 装载、K2 等待和第三个 tile 装载的顺序。换窗入口发 K2、前窗统一等待两块 K、提前归还 AIV credit 均保留为独立实验记录。仿真只覆盖 Score、分类和窗口进度。

接入宽批 owner 的实际选路后，复跑 H5632／H7168，MIX 指令跨度分别为 13.156／17.551 µs，较各自的 Q 留驻探针缩短 1.26%／7.98%。Score 与分类逐值一致。两组的 W2、W3 都出现独立的 K2 事件，在第二个 tile 装载之后、第三个 tile 装载之前等待。每窗 K2 DMA 与前两个 tile 的 MMAD 重叠约 0.312 µs，仍有约 0.51–0.54 µs 的 K2 就绪等待。

## A5 同卡验证

宿主机脚本使用共享 checkout、正在运行的 A5 容器和固定的容器可见设备。完成实际 NPU Tensor 的冒烟后，调用容器内三臂 runner。默认 BS32／Q4／H128K／R16K、四窗、miss 10%、seed 43、预取预算和 rank 起点均为 1024。

```bash
export KVIP_A5_ROOT=/home/w00568585/li-aligned-a5
export KVIP_A5_CONTAINER=lifetch-aligned-a5
export KVIP_A5_DEVICE=0
export KVIP_A5_REVISION=$(git rev-parse HEAD)
host=tests/operators/lifetch/run_bs32_qk_pipeline_host.sh
bash "$host" --sync-only
bash "$host" --skip-sync --short
bash "$host" --skip-sync
bash "$host" --skip-sync --trace
```

`--short` 改用 H16K／R4K。默认计时顺序为三臂正序和反序，同一张卡完成。计时和业务 trace 分开执行。结果目录由 `AB_ROOT` 打印，`summary.csv` 与 `summary.json` 记录 Hot、LI23、Terminal、图回放折算每次调用的 KV ready，以及逐请求各窗预取和最终 Get。业务 trace 模式生成各臂的 `lifetch_business_trace.json`，报告首个预取门铃和源打点阶段耗时。三臂的逐请求搬运计数发生变化时，报告保留原始数据并拒绝生成同口径性能比值。A5 性能待实测。
