# LIFetchV2 BS32 分核与限额错峰 A5 对照

实验固定 BS32、Q4、H128K、resident 16K、32 heads、seed 43，每波四请求。三臂共用同一个 `4f2624d87b174312e00cb8306eb0a09da1f9ddeb` 实验构建，原生 P4 走同库的原生发射入口。完整实验源码放在 `source_overlay/`，由 runner 与固定基线合成独立构建树。MR 的生产算子和默认分核接口沿用 main。

| 对照 | 变更 | A5 验证目的 |
|---|---|---|
| 低 miss 0／3／5% | P4、固定 W8、末波 20 AIC／6 Post 组 | 对比分数就绪、最后提交和端到端收益 |
| 均匀高 miss 15／20% | P4、固定 W8、W8 提前让核 | 后两臂只将 W2–W3 的 Score 从 28 调到 24 AIC，保留原 owner、末波七组及 CQ 协议 |
| 混合 miss 3／5／10／15／20% | 原顺序、重请求集中前置、每波最多两条重请求 | 三臂都走原生 P4，分散重请求并轮换 Post 槽位 |

P4 的首波使用 32 AIC，后续固定 24 AIC／48 AIV 做 Score，16 AIV 做四个 Post 组。W8 的 Score AIC 核表为 `32/28/28/24/24/24/24/18`。C20 保留前七波核表，将末波改为 20 AIC，使用与六个 Post 组匹配的 owner 表。混合用例使用生成时已知的重请求分类。线上启用仍需验证同请求、同层和同缓存 epoch 的先验。

## 已有证据

- 历史 MR59 A5 的均匀 miss 15%／20% 中，固定 W8 较 P4 多 42.33／65.19 µs。同版本的归因轨迹仍待补采。本脚本的核表消融基于固定的 MR55 实验构建，产出独立 A5 对照。
- 低 miss 的 C20 离线回放优势为 1.25–6.85 µs。A5 是否稳定领先仍待验证。
- 1,080 个全 BS 归一化条件中，降序集中前置退化 57 格，每波限两条观察到 0 格退化。用旧 A5 Score 时戳重新回放 BS32 后，错分一条重请求仍可造成退化。两组结果均来自离线模型。

## 宿主机运行

`tests/operators/lifetch/run_wave_stagger_host.sh` 在宿主机同步固定提交，并进入已运行的共享目录容器。12 默认使用 `kvaf_vllm_ascend`，20 默认使用 `lifetch-aligned-a5`。用 `KVIP_A5_CONTAINER` 覆盖容器名。用 `KVIP_A5_CONTAINER_ROOT` 或 `KVIP_WAVE_CONTAINER_REPO` 指定容器中的挂载路径。`KVIP_A5_DEVICE` 是容器可见卡序号。

```bash
export KVIP_A5_DEVICE=0
revision=$(git rev-parse HEAD)
bash tests/operators/lifetch/run_wave_stagger_host.sh \
  --machine 20 --revision "$revision" -- --trace
```

在 A5-12 把 `--machine 20` 改为 `--machine 12`。宿主机仅同步时使用 `--sync-only`。默认执行 `late8-miss10`、`late4-miss20`、`uniform-high-miss15` 和 `uniform-high-miss20`。传 `--case uniform-miss3 --case uniform-miss5` 选低 miss，传 `--all` 遍历 15 个输入。容器里直接调用 `bash tests/operators/lifetch/wave_stagger/run_a5.sh --all --dry-run` 可查看参数。

共享根缺省为 `/home/w00568585/li-aligned-a5`。准备已构建的 KVAF CPU 服务和设备库、LIDU op API 与 Python 扩展。容器用 KVAF CMake cache 提供的 CANN 环境。LIDU 可显式导出 `KVIP_LIDU_ROOT`。已有 URMA KVAF 服务时可传 `KVAF_SERVER`，否则启动此轮独立服务。输出保留在共享 `KVIP_A5_RESULTS` 下。

## 计时和轨迹

`--trace` 在图计时之外收集业务诊断，导出 `summary.json`、`transport_payload.csv` 和 `v2_business_trace.json`。`--msprof` 额外对每个用例的候选臂采集一次硬件 block 轨迹。默认 4 次预热、20 次计时。可以用 `KVIP_WAVE_ITERATIONS=4` 冒烟，追加 `--reverse` 反序复验。

逐臂校验请求原身份上的输入、Score、TopK、Get 指纹和去重计数。结合首个 WQE、最后 Score、旧波积压、最后提交标记和最后 CQ 观察解读 p50／p95。提交标记与设备观察时戳单独标注。图计时与加打点的设备轨迹来自不同调用。
