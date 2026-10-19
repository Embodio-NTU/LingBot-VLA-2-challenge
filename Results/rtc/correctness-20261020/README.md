# RTC 正确性与性能进度（2026-10-20）

这是实现验收进度，尚无成功率改善结论。分支dev/rtc；未改官方源码或执行器。

CPU第二轮12/12通过：同内核零引导一致、VJP解析/有限差分、负时间符号、强约束toy、权重/对齐/padding、NaN停机、prefix梯度边界、生命周期与融合/缓存。真实FeatureTransform测试的原始/融合块14有效维正逆变换max_abs均为2.384185791015625e-7，阈值2e-6。padding无法从物理14维恢复，不参与可逆断言。

真实8k模型：同grad内核零引导与原Euler逐元素一致，固定噪声重复一致，beta0不依赖target，fast速度trace的Euler重放一致。模型参数无梯度。跨fast/grad筛查失败：max_abs 0.0087890625，mean_abs 0.00170881，有2元素超过原筛查界。原始fast MoE自己也非逐元素可重复；保留原始路径与grad_zero闭环对照，不修改阈值。

实测a4/lyg2108 A10080GB，8k BF16/vision FA2，H50/flow10，compile关闭，合成三视角输入与固定noise。每条件预热2次、测10次，CUDA同步wall time：

| 路径 | 采样中位s | P95 s | 最大s | 峰值allocated GiB |
| --- | ---: | ---: | ---: | ---: |
| original | 1.25621 | 1.25942 | 1.25957 | 12.23270 |
| grad_zero | 1.67164 | 1.67808 | 1.67969 | 12.71973 |
| RTC beta5/alpha1/d0 | 3.06189 | 3.06971 | 3.07279 | 12.71974 |

100次连续RTC的live allocated全部12973322240字节，未见图泄漏；reserved峰值16.154GiB（与allocator缓存相关，不是live增长）。这组是采样性能，未含仿真/图像变换/网络，不能当端到端延迟。初次审计调用所有去噪步NaN/Inf=0；性能重复未逐步审计。阶段A逐次逐步审计会额外计时，另报端到端性能。

证据（完整JSON/日志不进Git）：a4 `/var/tmp/chenyuhong/rtc-correctness-20261019T2000Z/` 下 `unit-round2.log`、`codec-round2.json`、`diagnostics-round1/`、`profile-round2/report.json`；本地完整profile副本 `Operations/rtc/profile-20261019T2000Z/report.json`。

真实连续推理验收仍待补采/冻结与测量。这一门槛通过后才能进入阶段A。共享seed-v1仍在a3筛选。B6/B7不使用。

更新：真实连续pair验收β5/10均未通过双指标20%门槛，RTC退出闭环实验；见[验收报告](../real-gate-20261019/README.md)。先前“待真实验收”属于历史进度。
