# LingBot-VLA 2 / RoboTwin 2.0 RTC 设计与阶段 0 调查

状态：**用户已结束本轮实验并跳过后续阶段。组合推理为默认，RTC可显式选择；见[推理入口](../RTC/README.md)与[结项报告](../Results/rtc/final-20261020/README.md)。真实连续性门槛未通过的事实保留，后经用户指定完成RTC k35的240回合。下文阶段0及自动推进正文均为历史设计，不触发新任务，B6/B7许可已失效。** 日期：2026-10-20（Asia/Shanghai）。

## 审核后执行修订（优先于原阶段 0 文本）

用户批准 `A_sent` 缓存，不前置执行器内部夹爪裁剪/插值、不重建基线。阶段编号统一为 A、B、k37复核、C全量；原文 C/D 对应后两者。所有后续报告为知会，无等待审核点。用户最新资源修正：**B6/B7 禁用**，仅在已核验空闲、无冲突且仿真通过的其他 remote 上运行，GPU0未知占用不处理。

硬性正确性测试最多3轮，保持阈值、不硬覆盖；耗尽后删除RTC实验条件并完成组合基线。真实连续pair验收下降≥50%且配对CI上界<0直接推进；20–50%比较beta5/10进入A并记录灰区；<20%排查最多两轮，仍失败按上述回退规则执行。跨内核筛查失败保留grad_zero。NaN/Inf停止该组，在新目录以beta减半重跑，复发取1；异常率>2%且n≥200修复后新目录重跑。预算超预估30%依次停seed-v2、B缩3组、C去归因组、C仅8k。无候选过clean门槛时B回退到A最佳；k37复核仍无候选通过则暂停全量并上报。风险与稳健候选在预算允许时同入C，否则选稳健者。所有规则及证据写入decision_log。

实现/验收现状与实测性能见 `../Results/rtc/correctness-20261020/README.md`。不将synthetic profile作为真实连续观测验收。

代码基线 `0356e12`；工作分支 `dev/rtc`；独立工作树 `/home/CNS2026401561/Projects/LingBotVLA-rtc`（RBS-PC，`CNS202640156102`）。不修改原工作树、main、其他 agent 的工作区或既有结果。阶段 0 仅调查和提交本文；**审核通过前不实现 RTC、不扩展 seed、不启动 GPU 验收或评测**。

目标是不训练模型，在同步 RoboTwin 中检验跨块连续性是否改善成功率，尤其是 randomized 泛化与抖动/意图反复。保留 H=50、flow steps=10、单份 checkpoint、官方关节目标到仿真轨迹执行器。同步环境不存在推理期间的动作消耗，因而这里检验的是 RTC 的 inpainting 连续性机制，不能声称复现论文的异步延迟收益。

## 1. 阶段编号、审核点与 clean 门槛

为与用户最新的 C/D 门槛说法一致，采用以下编号；原请求中“阶段 C（全量）”在本文称 **D**，不遗漏原计划。

| 阶段 | 内容 | 出口 |
| --- | --- | --- |
| 0 | 代码调查与本设计 | 用户设计审核；本次必须停在这里 |
| 验收 | 实现、单元测试、真实网络固定样本、数值/资源检查 | 测试报告；未达阈值按第 7 节停下 |
| A | 8k 小任务集，原始/组合/RTC/零引导内核对照；两种设置 | 成功率、分类、配对统计与候选 k |
| B | 至多 6 组强度/衰减组合 | 候选参数；禁止借 randomized 数据训练 |
| C | 候选与 k=37 配对复核、clean 门槛、冻结 D 配置 | 无配置通过则暂停 D、上报 |
| D | 全 50 任务；先 8k 所有条件，中报后才 7k/9k | 分设置、分 checkpoint 结论 |

**统一 clean 门槛（用户最新修正，取代旧阈值）：** 相对于原始无平滑基线 k=37，设成功率配对差值为 Δ_clean（候选减基线，百分点），95% CI 为 [l,u]。仅当 `u >= 0 且 Δ_clean >= -5` 时通过。即 CI 不完全落在 0 以下，且点估计不低于 −5 个百分点。C 在六任务 ×20 seed 的 clean 集上每配置最多 120 回合；不再使用“CI 下界 ≥ −3”。A/B 的同 k 分析用于筛选与机制归因，不能取代 C 对最佳原始基线 k=37 的门槛。

D 及最终报告分别给出 clean、randomized 的 Δ 和 CI。“不显著”只写作**未检出退化**，不作非劣性或等效性证明。通过 clean 门槛后主要看 randomized 增益；综合均值不掩盖任一设置的变化。若 randomized 点估计最优候选与更稳健候选不同，报告两者证据；是否把两者都带入 D 由用户审核决定，不擅自扩大条件。探索集多次比较与样本选择的偏差必须披露。

## 2. 调查来源与可复核证据

本地官方快照记为 `S = Competition/Code/lingbot-vla-v2/`。该目录保持原样，未来补丁只应用于全新 runtime 副本。以下行号是当前快照的定位辅助，SHA256 和提交用于固定版本。

| 问题 | 实际代码位置 / 已核验内容 |
| --- | --- |
| 流匹配训练与采样 | `S/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py:787`、`:920`、`:1004` |
| MoE grad/no_grad 分支 | `S/lingbotvla/models/vla/lingbot_vla/qwen2_action_expert.py:303`，以及 fused MoE 自定义 backward |
| 归一化与逆变换 | `S/lingbotvla/data/vla_data/transform.py:98`、`:160`；`utils.py:66` 的 FeatureTransform、`:385`、`:490` |
| 实际评测客户端 | 原工作树只读 `Operations/ablation/v2/taskready/episode.py:47–79`；远端 k-valid-v2 对应部署 |
| 实际服务器包装 | a3：`/mnt/cyh/lingbot_ablation_20261017_222248/k_valid_v2/scripts/{inference_policy.py,server.py}` |
| 官方执行器 | a3：`/var/tmp/chenyuhong/robotwin2/RoboTwin/envs/_base_task.py:1552`、`envs/robot/robot.py:494`、`:628` |
| 历史结果 | a3：`/mnt/cyh/lingbot_ablation_20261017_222248/reports/episodes-v2.csv`，不是旧 `episodes.csv` |
| 论文 | Black、Galliker、Levine，[Real-Time Execution of Action Chunking Flow Policies, v2](https://arxiv.org/html/2506.07339v2)，第 3 节公式 (2)–(5) |

已核验 SHA256：

```text
modeling_lingbot_vla_v2.py
9b3c9a2ad6823f9d58da51b732477785a1e4db0d29db80e030e094c7b605e40c
qwen2_action_expert.py
2221459c676c27eb70e13edd29d6e25c2c6008a1fc3f0b7c820b8abbbf11aff6
实际部署 inference_policy.py
74b63e82374751e426cee9b14d82efdc2dda825590408f16600723f92112e418
实际部署 server.py
22d85f3ff41ce1c73c8762ebe2f7d2af95e14278258621000026f5ca0c2c16a3
实际 robotwin_norm.json
bccf8d00c0bae955802c9d9522383b8f38761e568af6a49852b64184f095a4bc
历史 reports/episodes-v2.csv
0053d2a5a90dbdbeb9f846919a61225b19db532cf6a9b3b2589d73bd7d5e4090
valid_seeds-r004.json
e94062541d6253dacfa96d9181f1de406d198979f7c71b25777ba2af679a1468
```

远端源码在 `/media/home/chenyuhong/lingbot/native_sources/repos/lingbot-vla-v2` 的模型文件已与快照核对。部署前仍需保存运行副本、环境、权重及统计量的 manifest，不能仅凭文件名假定相同。

7k/8k/9k 完整 checkpoint 的已知来源为 a4 的 `/media/home/chenyuhong/lingbot/checkpoints/train_clean_50k_mbs16_resume1000_20261015/checkpoints/global_step_{7000,8000,9000}`；评测 worker 使用既有部署权重时，要验证导出与来源对应及文件哈希，不能假定跨节点目录共享。本次没有转换或分发权重。

### 2.1 去噪与时间方向

训练为 `x_t = t*noise + (1-t)*actions`，速度目标 `noise-actions`。因此代码 **t=1 是噪声，t=0 是动作**；论文 τ 从噪声到数据，映射为 `τ=1-t`，论文速度 u=−v。

`sample_actions` 只在开始生成一次高斯噪声，形状 `(B,50,55)`。循环为负 `dt=-1/num_steps`、`x_t += dt*v_t`、`time += dt`；**没有每步额外随机噪声**。时间与 dt 使用 state dtype（部署为 BF16），循环停止条件 `time >= -dt/2`。实现不能擅自把时间改成 FP32 或改更新次序，否则严格逐元素回归可能失败。`x_t=noise` 后原位更新；固定噪声模板必须每次 clone。

VLM prefix 只在一次推理开始时编码一次，KV cache 在该次 10 步中复用；不同观测不能复用旧 VLM cache。动作 suffix 接收当前 state、当前噪声块与时间，没有上一块或图像历史输入。实际部署 session 的 policy_seed=0 控制 CPU FP32 RNG 流，再转 BF16；**固定 policy_seed 不等于每次重规划使用同一张初始噪声**，它仍然逐次抽新噪声。

### 2.2 执行循环与 k

客户端发送三视角 RGB、14 维 state 与 instruction；服务端一次返回 `(50,14)`。`k` 在客户端 `for action in actions[:job['k']]` 生效；每一步交给未修改的 `env.take_action(action)`，达到成功/步数上限提前停止。剩余动作目前直接丢弃，再获取观测并推理；服务端 `use_length=50, chunk_ret=True, compile=False`。

现有策略层没有块融合、temporal ensemble、RTC 或异步执行。**官方执行器已有 TOPP、夹爪插值与物理控制**，不能把“策略层无平滑”说成“底层完全不插值”。同步推理期间仿真暂停。

使用 `e = take_action_cnt_after - take_action_cnt_before` 对齐，不能盲用请求的 k。没有提前终止时 e=k。0<e≤k；终止后不再推理。`e=H` 没有重叠；重置、异常和会话关闭均清理旧块。

### 2.3 动作维度与归一化

`subtract_state:false`，动作是**绝对关节目标**，不是增量或末端速度。

| 物理 14 维索引（从 0 开始） | 含义 | 模型 canonical 55 维位置 |
| --- | --- | --- |
| 0–5 | 左臂六关节目标，rad | 0–5 |
| 6 | 左夹爪，0 闭 / 1 开 | 28 |
| 7–12 | 右臂六关节目标，rad | 6–11 |
| 13 | 右夹爪，0 闭 / 1 开 | 29 |

其余为 padding；从运行时 FeatureTransform 提取 active mask 与正逆映射并断言，而非把另一机器人映射硬编码进去。state 同样要经过已冻结的变换。

实际 `bounds_99_woclip` 使用 checkpoint 配套统计量的 q01、q99：

```text
z = 2 * (a - q01) / (q99 - q01 + 1e-6) - 1
a = ((z + 1) / 2) * (q99 - q01 + 1e-6) + q01
```

该模式**不 clip**，也不保证 z∈[−1,1]；不重算统计量。部署统计量夹爪 q01=0、q99=0.9998。约束、融合、误差比较在 canonical 归一化空间；物理幅度另按关节 rad 和夹爪分别报告。

现有 joint state getter 读的是 **drive target**，并非实测关节 qpos；夹爪 state 也是指令值。不能从这些日志把“目标来回”直接解释成“末端真的来回”。若要物理反转指标，必须另记录真实机器人 link pose/qpos，只读采集，不改成功判定。

### 2.4 裁剪与缓存：必须审核的接口差异

已核验路径：`sample_actions → FeatureTransform.unapply → server response → actions[:k] → env.take_action`。这里没有额外策略裁剪。底层 `_base_task.py:1682` 先从当前夹爪目标到请求目标做 `linspace`，随后 `robot.py:631` 在每个物理子步 `set_gripper` 内 `np.clip(gripper_val,0,1)`；`:648–650` 还有相对夹爪值的限幅逻辑，`:657` 裁剪 drive velocity delta。关节目标经过 TOPP，执行轨迹不能用一个简单 clip 替代。

用户要求的原则是正确的：**Y 来源必须是最终输出管线，而非裸网络预测；组合基线缓存融合后输出；任何已有策略裁剪后再重新归一化。** 但当前底层裁剪在插值之后，且未执行的 H−e 步没有真实执行轨迹。以下两个概念不能混称“实际下发”：

1. `A_sent`：确实交给 `env.take_action` 的高层目标块（未执行尾段是该管线已准备好的目标，而非声称已执行）。它精确满足策略端最终输出缓存，当前没有策略 clip；`Y_sent=normalize(A_sent)`，不能缓存原始 canonical 网络输出。
2. `A_effective`：物理子步裁剪/限幅后的指令序列。它不是 `(50,14)` 高层块，尾段也不存在，无法在不执行尾段或改动执行器的前提下作为所要求的旧块尾段 Y。

**推荐审核选择：保留原始执行轨迹，以 A_sent 作为高层“所有策略后处理后”缓存，明确其不等于底层裁剪后的物理序列；同时记录请求夹爪越界率与底层可观察目标。** 输出顺序冻结为 `network →（组合基线：融合）→ 已有策略后处理（当前恒等）→ physical A_sent → 再归一化并缓存`。客户端确认 block_id、e；下一请求携带实际最终块的哈希/必要数据回传，防止服务端缓存早于客户端后处理。

若用户要求 Y 的夹爪一定在 [0,1]，替代方案是对**全部条件新增相同的高层夹爪 clip** 后下发和缓存；这不改官方执行器，却可能改变插值轨迹，必须重新建立原始基线且作为额外干预披露。仅为 Y 裁剪而实际发送未裁剪块也不满足“缓存实际下发”的要求，不采用。**本项是阶段 0 的待决事项；未确认前不实现缓存或启动比较。**

## 3. 梯度可行性与开销

推理包装有 `@torch.no_grad()`，但可以在独立 RTC sampler 内局部 `torch.enable_grad()`。所有模型参数保持 `requires_grad=False`，仅 x 求导；不要 `model.train()`。VLM 图像/text prefix 在 no_grad 下计算，递归 detach KV cache；动作专家的状态投影、时间条件与输出速度对 x 保持计算图。每步只保留一个 expert forward+VJP，完成后 detach 下一步 x，`create_graph=False`，不跨 flow 步累积图。no_grad 与 inference_mode 不等价：不得把 RTC 包在现有 warmup 的 inference_mode 内，也不能把无法被 backward 保存的 inference tensor 当普通 detached cache 使用。

重要混杂：`qwen2_action_expert.py:303` 只有 no_grad 才走 `robby_moe_forward` 快路径；开启 grad 后转 fused MoE。源码存在输入/路由权重 backward，但 CUDA 扩展能否在当前环境正确工作必须实测。top-k 路由只分段可导；不对离散专家选择求导。这里**不能保证 grad=0 路线和原始快内核逐元素相同**。

因此保留两类零引导检查：原始分支 beta=0 直接走原 sampler，确保严格恒等；RTC 内核控制使用同一 grad 路径、相同噪声、beta=0，用于把内核变化和引导效果分开。不得用前者替代后者的验证。

历史 110 次调用的推理中位数约 1.083 s、均值约 1.5 s，仅作背景。未做本次 GPU profile；估计 RTC 每次新增 **0.4–2 s、峰值 1–6 GiB**（非保证，不能当已验证）。审核后用相同固定观测和噪声，warmup 后 CUDA events/同步计时，比较原始、grad-zero、RTC；分别报 prefix、expert forward、VJP、变换/传输、端到端中位数/P95、CUDA allocated/reserved 峰值、CPU 时间与 100 次内存稳定性。以实际空闲显存决定单卡进程数，不按估计超卖。

## 4. RTC 设计

### 4.1 重叠对齐与权重

旧最终块记 A_old，已执行 e 步，L=H−e。新第 i 步的目标为 `Y[i]=normalize(A_old[e+i])`，i∈[0,L)；e=k 时就是旧 k..H−1 对新 0..H−k−1。非重叠目标只作零填充且权重为 0，不是额外“回零”约束。

在 canonical 55 维中定义 `W[i,j]=w_i*m_j`，m_j 是 active mask；夹爪 multiplier 默认 1。同步默认 d=0，备选 d∈{1,2,3}，要求 d≤L；d>0 仅作为权重前缀消融，不模拟不存在的推理延迟。

```text
w_i = 1                                      if i < d
      c_i * expm1(alpha*c_i)/expm1(alpha)     if d <= i < L
      0                                      if i >= L
c_i = (L-i)/(L-d+1)
```

alpha=1 对应论文软 mask；增加 alpha 加速衰减。alpha→0 使用稳定极限 c_i²。d=L 时全部重叠权重 1；L=0 直接无引导。不把前 d 步硬覆盖为旧值；有限步数的软“冻结”不承诺精确相等。

### 4.2 ΠGDM 的时间换算、VJP 与截断

在代码 t 约定下，每一个去噪步：

```text
v = expert(x, t, current_state, detached_prefix_KV)
f = x - t*v                                 # 完成去噪动作的估计
r = (W * (Y-f)).detach()                     # W 恰好使用一次
g = VJP(f, x, cotangent=r)                   # J_f^T r
lambda(t) = min(beta, (t*t + (1-t)*(1-t))/(t*(1-t)))
v_guided = v - lambda(t)*g
x_next = x + dt*v_guided                     # dt<0，因此朝 Y 修正
```

分母为 0 的数学端点直接取 beta，不能先除 0 再 min。沿用原 BF16 时间网格与 Euler 次序，权重、标量系数、残差/范数统计用 FP32；VJP 按模型支持的 dtype 回传，并记录转换。不误用 `||W*(Y-f)||²` 得到 W²；不漏掉 f 中的 `-t*dv/dx`。`autograd.grad` 的 grad_outputs 必须 detach，不求二阶图。上式是论文公式换元后的**减号**，不能把论文正号直接加到代码负时间速度上。

默认只截断标量 lambda≤beta，不暗中增加硬覆盖、梯度投影或强制平滑；若实测要求额外梯度 norm clip，那是新超参和算法变更，需要先报告。非重叠处残差为 0，但 VJP 可通过模型时间步间注意力影响非重叠 x，这是预期耦合。

### 4.3 夹爪、噪声与组合基线

夹爪以连续归一化目标参与约束，默认权重与关节相同；不四舍五入、不新增二值阈值或执行迟滞。原因是二值化会制造新边界跳变，也可能把接触动作锁死。夹爪统计单独报告；如持续约束阻碍必要开合，先报告并提出 multiplier 消融，不能事后悄悄关掉夹爪约束。

三条主条件：原始（每次新噪声，无融合）、组合基线（固定初始噪声 + 线性交叉渐变）、RTC（每次新噪声 + ΠGDM）。零引导内核条件为机制控制。组合基线每个 episode 使用相同 policy_seed 生成的模板，每次 clone；重叠段 `a_i=1-i/(L-1)`，`Z_out[i]=a_i*Z_old[e+i]+(1-a_i)*Z_new[i]`，L=1 时 a_0=1，尾段保持新块。先融合，再走同一最终输出管线，再重新归一化缓存；不缓存融合前预测。它同时改了噪声和融合，若胜出只能归因于“组合干预”，不能区分两者贡献。

首次推理/无重叠时无引导、无融合。RTC 与原始使用相同初始化 RNG 规则，但 episode 发展后调用次数可能不同；不能假称整段闭环噪声一一配对。固定样本验收才对每对推理显式使用同一噪声张量。

### 4.4 接口、隔离与超参

新增独立 RTC 模块、可审计 runtime 补丁与专用客户端，不修改官方快照/底层执行器。模型服务器基础对象共享只读参数，但各 session 独立旧块、block_id、实际 e、噪声 RNG、诊断缓冲。现有 session 浅复制不自动保证新增缓存独立；reset/close/失败都必须清空。过期 block_id、e 越界、norm hash 不同、缓存形状不符直接报错，不静默回退。输出仍为 50×14，附带 block_id、噪声 hash、数值和时延诊断；服务器 metadata 声明 RTC/融合/内核分支，客户端原“必须无 RTC”断言仅在新隔离适配器中按条件改写。

| 超参 | 初始值 | 计划范围 / 解释 |
| --- | --- | --- |
| beta（引导强度上限） | 5 | B 使用 1、3、5 |
| alpha（软 mask 衰减） | 1 | B 使用 0.5、1，与 beta 共至多 6 组 |
| d | 0 | 1–3 仅诊断；不自动加到上述 6 组外 |
| gripper multiplier | 1 | 固定，需改则先报告 |
| H / flow steps | 50 / 10 | 固定 |
| k / 实际 e | A：20、35；RTC 另 10 | C 复核 37；e 由执行反馈 |

## 5. 固定样本、seed 与输出协议

### 5.1 真实网络样本必须来自同一 episode 的连续推理

固定样本必须包含 `(obs_t, A_sent_t, obs_{t+e}, e)`，并保存 t、episode/task/setting/seed、instruction、三视角原图与预处理参数、14 维 state、实际 e、全部 50 步目标、固定噪声及 hash、checkpoint/norm/代码 hash。验收在 obs_{t+e} 上使用来自同一 episode 的 A_sent_t[e:]。不拼凑无关观测，不使用同一观测代替下一次真实观测。

历史诊断 `artifacts/inference/0000.npz` 部分有 head/left/right/state/actions/step，先逐文件核对相邻推理点、动作是否最终下发以及 e 是否可还原；存在图像并不意味着可直接用作配对 fixture。若缺少任一必要项，设计审核后使用**原始基线**在 click_bell、click_alarmclock、lift_pot，clean/randomized 各暂定 3 回合（18 回合；足够后停止）补采。保存完整连续推理点，覆盖接触/下压及抬起阶段，选择规则只依任务阶段和数据完整性，不依 RTC 效果。冻结 manifest、样本列表、SHA256 后才比较模型；若样本不足以估计配对 CI，先报告并统一补采，不挑好看的 pair。

### 5.2 共享 seed 清单（审核后才创建）

现有 frozen r004：
`/mnt/cyh/lingbot_ablation_20261017_222248/k_valid_v2/seed_manifests/valid_seeds-r004.json`，50×2×10。首 10 个顺序、case、instruction 保持不变。新共享根仅使用用户授权的 `/mnt/cyh/lingbot-shared-seeds/<UTC时间戳>/`，不改历史结果。

v1 阻塞准备：click_bell、click_alarmclock、lift_pot、move_can_pot、place_can_basket、hanging_mug、press_stapler、stamp_seal 共 8 任务 ×2 设置补至 20 个有效 seed；后两任务用于与历史路线共用清单，不能擅自加入 RTC 主任务集。其余 84 个 task-setting 保留 10 个。v2 后台准备其余项扩至 20：v1 已扩展的16项完整20 seed保持不变，其余84项的原10 seed前缀保持不变，只追加新seed；v1 文件不被覆盖。原 clean 50-seed 清单只能提供候选来源，不能代替当前专家可行性验证。

候选 seed 在 0..399 内按固定顺序；有限并行窗口筛查，低 seed 结果确定后才能冻结最先有效的 20 个，不能按先完成者选 seed。严格沿用 `play_once → close_env → plan_success && check_success` 的有效性规则及 instruction 生成/回退规则。达到候选上限仍不足时上报，不放宽有效性。

每版本保存清单、来源说明、case/instruction/scene hash、SHA256，发布后只读；消费方验证 hash。历史路线使用相同 v1；已获共享授权，但尚未给出消息接收渠道，不通过工具擅自发送消息。D 仍用原始 10 seed，不把扩展集替换为更容易的样本。A/B/C 报告原始 10 和新增 10 的分层结果。

### 5.3 结果与状态

所有新评测输出到新的 `/var/tmp/chenyuhong/lingbot-rtc-<UTC时间戳>/` 专用根；实际节点本地路径由 paths 配置给出。共享发布只限上述获批 seed 根；其他共享路径另需明确授权。可复用旧只读结果仅在 checkpoint、精度、attention、norm、任务配置、seed/case/instruction、k、代码协议完全一致且元数据齐全时；否则重跑到新目录。

保持每 episode 一行 CSV、`status ∈ {valid, invalid_env, runtime_error}`，以及独立每推理/每 flow 步 JSONL、视频、fixture manifest；不得把 runtime_error 伪装成 invalid_env。CSV 保留 condition、ckpt、k/e、setting、task、seed、success、状态、case/seed/code/norm hash、GPU、精度/attention、推理次数/时长、跳变/夹爪汇总、NaN/Inf 计数与分类版本。终止试跑保留产物，新尝试建新目录，不覆盖成功行或“修好”旧行。

## 6. 正确性与真实网络验收（阶段 A 前）

测试顺序从解析 toy 到真实模型，不能先跑 A 再解释失败。每个失败最多两次有记录的修复尝试；仍不通过即停下报告，不能降低门槛。

| 项目 | 固定方法与通过条件 |
| --- | --- |
| 零引导严格回归 | 固定输入与显式 noise clone，原 sampler vs beta=0 兼容分支，全部 50×55 `torch.equal`；同 grad 内核的无引导实现也逐元素一致。不用近似误差冒充逐元素一致 |
| 内核混杂筛查 | 原快内核 vs grad-zero：逐维报告误差；BF16 数值筛查为 `abs(Δz) <= 2^-7*max(1,abs(z_ref))`（active 全维），另报 ULP/物理 rad。通过只是数值筛查，不证明闭环等效；不通过保留独立控制并报告 |
| VJP / 符号 / W 一次 | 可解析线性流及数值有限差分（FP64 toy），验证 `x-t*v`、负时间方向、W 非 W²、padding mask、端点稳定 |
| 强引导近零 | 解析可收敛 toy，使用固定强度/步长组合，重叠 MSE<1e-6，无硬覆盖。**真实 BF16 10 步不能保证 beta 越大误差越小或精确为零**；真实强度扫必须有限且稳定，报告误差曲线。若用户将真实网络“近零”作为硬门槛，需要另定可达阈值，不能用覆盖伪造 |
| 真实连续 pair | 相同固定 next-observation/noise，在 k 对应 e 的重叠段比较原始与 RTC；主要指标为 active 维 `sum(W*(Z-Y)^2)/sum(W)`，另报不加权、双臂/夹爪误差 |
| 真实通过阈值 | 相对基线重叠误差下降 **≥20% 是硬线**；默认目标≥50%。20–49% 必须在 A 前排查原因、提交报告，等待结论，不因过硬线自动进 A；<20% 不通过。基线误差近零的 pair 只报绝对量，不除零或按比值筛掉坏 pair |
| 边界改善 | `||Z_new[0]-Y[0]||` 在固定 pair 上中位数下降≥20%，配对差值 bootstrap CI 上界<0；分关节/夹爪报告。另报物理边界，不以此代替成功率 |
| 生命周期/梯度 | 首块、e=1/k/H、L=0/1、d 边界、session 交错/重置/断连、错误 block_id、最终输出缓存 round-trip；参数 grad 为空、prefix 无图、连续 100 次无逐步显存增长 |
| 数值 | 每步 x/v/f/r/g/lambda*g/更新后 x 全 finite；任何 NaN/Inf 立即停组并报告 |

真实误差下降按 pair 等权先聚合到 episode，再按 task-setting 等权；固定后不改变分母。下降率定义为 `1-MSE_RTC/MSE_base`（并报告绝对差），使用 episode cluster bootstrap 避免把同回合多个 pair 当独立样本。边界差检验同样保留 episode 聚类。默认 beta=5 不达标先查时间符号、归一化、Y 对齐、MoE backward、clip/缓存、BF16 与强度稳定区，不能直接把成功率结果用来豁免测试。

若 kernel-zero 在 A 与原始相比有明显差异，则 D 加入同 k kernel-zero 控制。只有数值筛查通过且 A 的原始-vs-zero 配对 CI 包含 0 时可考虑省略，报告仍说明“未检出差异”不等于证明内核无影响。

## 7. 指标、数值监控与 randomized 失败分类

### 7.1 动作与耗时指标

每个块边界记录两种幅度：计划替换差 `new[0]−old[e]`（用户指定，与旧未执行下一步比较），真实高层指令相邻差 `new[0]−old[e−1]`（与最后已执行目标比较）。e=H 无第一种，明确 NA。canonical active 维 RMS/L2、逐关节 rad、夹爪连续量分别汇总；报告相同噪声离线 pair 和真实闭环的差异。

夹爪记录每 episode 开合次数与连续 total variation；计数采用仅用于统计的迟滞：≤0.2 为闭、≥0.8 为开、中间保持前状态。初始中间态不算切换，记录未决数；不把统计阈值应用到动作。左右独立，按执行目标序列而非把未执行 50 步全部计入。每 episode 记录推理次数、每次/总推理时间、执行墙钟、动作数、达到成功的时间/步数。

### 7.2 每 flow 步数值日志

每次推理每去噪步保存 `t, dt, lambda, ||v||, ||g||, ||lambda*g||, ratio`，其中 ratio=`||lambda*g||₂/max(||v||₂,eps)`；范数在 active 维统计，eps 固定为 1e-12，记录 near-zero denominator，另存全 55 维 norm 以观察 padding 耦合。原始/组合条件 correction=0，ratio=0；无需伪造不存在的 VJP。

同时记录 x/v/f/r/g/修正项/更新后的 NaN、+Inf、−Inf 计数。按 condition/ckpt/k/setting、flow step 汇总中位数、P95、最大值，另报跨全部步汇总；不能仅平均掩盖早期爆炸。**任何 NaN/Inf 立即停止该组派发并上报，保留现场**；受影响 episode 标 runtime_error。此规则不等待 200 回合，也不通过重新抽噪声隐藏。

### 7.3 失败分类与固定标准

A 起覆盖 clean/randomized，但 randomized 为必需分类对象。每个 valid 且 success=0 的 episode 给一个主类别，可附次级标签/不确定标记；invalid_env/runtime_error 不当作策略失败视频。先对原始/组合/RTC 少量随机抽取、打乱条件标签的视频试标，暂定每类条件各 4 条（不足时全取），修订 rubric 后冻结版本和视频 hash，再重新标 pilot。未见足够该类例子时记录，不凭空凑齐。条件尽量盲化，保留时间戳证据；可疑案例复核，不声称仅凭视频获知模型内部感知。

| 主类别 | 可观察标准与排除歧义 |
| --- | --- |
| 感知/找错目标 | 持续朝错误对象/任务角色操作，能在画面中明确指出目标身份；遮挡下不能确认则其他/不确定。不是从一次偏移就推断感知失败 |
| 干扰物误导 | 明确与非任务干扰物建立操作/持续追随而丢失目标；有接触或轨迹证据。与找错目标重叠时，本类优先，避免重复计数 |
| 位置偏差 | 指向正确目标、意图方向稳定，但抓取/按压/放置位置持续偏移、错过接触或落点；无多次反复切换主证据 |
| 抖动/意图反复 | 正确目标附近至少两次可见方向反转/重复接近撤回，或夹爪开合来回，任务没有推进；需时间戳，不能只凭高频小噪声。若错误目标是根因，归前两类并附次标签 |
| 其他 | 稳定性/碰撞/滑落/超时等不满足前四类，或画面不足以判断；写明具体原因与不确定性 |

优先级：明确干扰物→明确其他错误目标→正确目标上的反复→稳定位置偏差→其他。视频行为分类不作因果证明；“收益主要来自某类”以每类失败数量/全部 valid episode 率及配对类别转移表支持，不能只比较失败内部百分比。报告原始、组合与 RTC 的每类绝对数、率、未知数、成功转移；clean 同样保留辅助分类。必要时补看腕部视角，不改成功标签。

## 8. 任务选择、实验与 GPU 时间

### 8.1 六任务的选择证据

主任务 click_bell；诊断锚点 lift_pot、move_can_pot 来自已有明确失败诊断；另外选择 click_alarmclock、place_can_basket、hanging_mug。**后 3 个是基于 k 敏感性的候选，尚未逐条视频确认“明显抖动”，不能把代理指标说成视频结论。** 验收补采/视频 pilot 时核对并报告；若无反复证据，保留其为泛化敏感任务，若要替换必须在 A 前冻结并报告理由。

依据 `episodes-v2.csv` 中 `phase=fine,status=valid,excluded!=true,group_withdrawn!=true` 的 24000 行完整结果：k∈{30,33,34,35,36,37,40,50}×3 ckpt×50 tasks×2 settings×10。对每个 task-setting 先取每 ckpt 的 k 最大-最小成功率，再对 3 ckpt 平均，候选平均成功率限制在 20–80% 避免地板/天花板。此排序是选择证据，不是独立验证集结论。

| 任务 | 历史证据 / 选择原因 |
| --- | --- |
| click_bell | clean 均值 65.42%，平均 k 极差 100pp；8k 十 seed：k30=3、33=6、34=8、35/36/37=10、40=9、50=0 次成功 |
| lift_pot | 既有专门失败诊断和 k 对照录像，检验接触/提起阶段连续性；尚不能将全部失败归为抖动 |
| move_can_pot | 既有专门失败诊断和 k 对照录像，检验长时序接近/操作阶段 |
| click_alarmclock | clean 均值 48.33%，k 极差 70pp；randomized 极差 33.33pp；高 k 敏感候选 |
| place_can_basket | clean 均值 55.00%、randomized 30.42%，两者 k 极差均 46.67pp |
| hanging_mug | clean 均值 52.92%，k 极差 43.33pp；去除已入选任务后的高敏感候选 |

可复查诊断根（a3，只读）：`/var/tmp/chenyuhong/click-bell-clean-k-20261019-223449`、`lift-pot-k-20261019-220102`、`move-can-pot-k-20261019-221919`，具体视频与 NPZ 要在 manifest 中逐项列出。已有 click_bell 目标夹爪切换计数并不高（左约 1、右 0）；**“夹爪在铃上方抖”可能指机械臂/末端方向反复，而非夹爪开合频繁**。不能以夹爪次数唯一解释成功率。

### 8.2 阶段 A / B / C

A：ckpt 8k，六任务，clean 与 randomized **各**20 回合；原始、组合、RTC、grad-zero × k∈{20,35}，共 1920 回合。再加 **RTC-only k=10，两种设置，共 240**，最大 2160 回合。保留 k=10 是为了检验更短执行是否变得可用；没有同 k 原始对照时不得把 RTC10 vs baseline35 的差归为纯 RTC 效果，需要归因时另报请求同 k 控制，不偷偷扩大组数。按任务/设置配对 seed，使用冻结清单。

B：在 A 最佳候选 k 上扫 beta∈{1,3,5}×alpha∈{0.5,1}，d=0，至多 6 组；六任务×两设置×20，最多 1440 回合。完全相同 A 配置可复用，不能把重复行当新增样本。若 k=10 最优，同样进入 k* 选择，不强行排除。

C：追加原始 k37 与同参数 RTC k37（每条件 240 回合，最多 480），并对 k* 配置与原始37按同一 seed 做 clean 门槛和 randomized 配对复核；k* 结果满足冻结协议可复用。若有内核混杂，追加同 k grad-zero（每条件最多 240）。无配置通过第 1 节 clean 门槛则**暂停 D 并上报**。k*=35 与37 无显著差异时收敛到37；确有显著优势才保留35分支，避免把平台噪声当提升。k*=10/20 的候选保留短 k 分支并报告差异 CI；即使点估计更高，也不能把未显著差异宣称为优势。

每阶段完成后报告成功率±95% CI、相对原始/组合的配对差值与检验、数值/异常/失败分类、GPU小时、下一步。不在 A 中合并 clean/randomized 给唯一 headline。

### 8.3 阶段 D（原计划的全量 C）

50 任务×2 设置×每任务原始10 seed，3 checkpoint（7k/8k/9k）。

- 若选37（含35与37未检出差异后合并），条件为原始37、RTC37，共 6000 回合。
- 若选10/20，或35显著更好，条件为原始37、RTC k*、RTC37，共 9000。RTC k* vs 原始37是部署比较；RTC37 vs 原始37、RTC k* vs RTC37分别用于方法与执行长度归因。
- 若保留 grad-zero 控制，每一个完整条件再加 3000 回合；不得省略已知混杂后声称纯方法收益。组合基线主要在 A/C 比较，若要进入 D 则另列 3000 回合成本并审核。

**先做 8k 的全部入选条件**（每条件 1000 回合），提交中期报告，确认无停止条件后再进行7k/9k；不预先占满后两 checkpoint 队列。最终按 checkpoint 和 setting 分开报告；全3ckpt汇总 bootstrap 保留同 seed 跨 ckpt 的相关性。D 仍是探索评测，不能冒称比赛要求的10000回合正式结果。

### 8.4 统计协议

成功率分母只用 valid，另外列 invalid_env/runtime_error 和尝试总数；不能通过补 seed 替换策略失败或 runtime_error。配对键 `(checkpoint,task,setting,seed)`，两边有效才进入配对检验，同时报告因缺失丢失的 pair。无效场景不改成功判定；hash 不匹配停查。

沿用配对 bootstrap：1000 次、统计 RNG seed=20261017，按 task 内 seed 重采样、两条件索引完全相同，任务等权；clean/randomized 分开，episode 聚类用于多推理指标，跨 checkpoint 用同一 scene seed 重采样。成功率 CI、配对差值 95% percentile CI、双侧 exact McNemar（不一致成功对）都报告。单任务/多条件检验标明探索性；不通过反复挑 k/seed 追求 p<0.05。无不一致对时检验 p=1，缺配对时 NA，不填假零。

### 8.5 预算：估计，非实测承诺

历史完整 k35：clean 平均 96.84 s/episode、8.06 次推理；randomized 132.02 s、14.28 次。六任务8k分别约91.30 s/5.8次与126.94 s/12次。以下包含 RTC 开销、重载和日志余量，但依赖未完成的 profile；不含无限重试。

| 项目 | 最大/暂定回合数 | 估计 GPU·h |
| --- | --- | --- |
| 实现后正确性/真实模型 profile | 固定样本 | 2–4 |
| 必要时原始基线连续观测补采 | 暂定18 | 1–3 |
| seed v1 专家可行性扩展 | 8任务×2设置 | 4–8 |
| seed v2 非阻塞扩展 | 其余84项 | 15–40；不阻塞 RTC A |
| A（含 RTC10、两设置、内核控制） | 2160 | 80–115 |
| B（复用后可减少） | 1440 | 60–90 |
| C（含可能一个内核控制） | 480–720 | 18–32 |
| D 两条件，全3ckpt | 6000 | 220–300 |
| D 每增加一个完整条件 | +3000 | +100–150 |

例如实际持续可用7卡时，A 理想墙钟约11.5–16.5小时；队列、显存、仿真CPU/渲染和节点就绪均会延长。D 8k部分约占总预算1/3；每阶段按实测重新估算，不把可用节点数写成固定配额。

## 9. 资源与停止条件

当前授权范围：a3及其余**空闲且本项目可用的 remote compute 节点**，明确排除B6/lyg2112、B7/lyg2120。先检查当前网络/VPN/DNS，读 SSH config 及 Include，用 `ssh -G` 确认实际端点/跳板；按实际 hostname 去重，不把多个别名算多份 GPU。逐节点核对账号、nvidia-smi、当前进程归属、CPU/内存、RoboTwin headless 渲染与依赖，只读检查成功后才安排新专用 runtime。不能依据旧记录判断空闲。

特殊禁令不被“所有空闲 remote”解除：不使用 fht-al，不把 relay/RBS-PC 当GPU worker，不擅用其他用户进程/目录或修改共享环境，不对共享挂载全盘扫描。pubuser 节点默认个人路径仍为 `/media/pubuser/cyh`，写共享路径需精确授权，未具备路径授权时不上任务。所有运行目录使用 task-specific timestamp，代码和结果保留节点 manifest。

B6/B7不连接、不使用；旧借用条款已被用户最新指令撤销。其他空闲 remote 也需确认无路线冲突；不得抢占、停止未知或他人任务。**GPU0 不明占用不处理**。先前 a3 GPU0 有不明约28 GiB占用的快照，不当作当前状态，也不按旧PID操作。

立即停止并上报的条件：

- 正确性验收失败且两次修复仍未通过；真实样本重叠下降<20%，或20–49%尚未完成原因排查和报告。
- 任意一步 NaN/Inf；停止该组，不等待样本量阈值。
- 每组 `runtime_error/(valid+runtime_error)>2%`，且分母≥200。单个 setting 的 A 组只有120，未达阈值时标记“样本不足，未触发统计判断”，不能写异常率验收通过；仍实时记录异常。
- 超过实际授权空闲资源、资源冲突、历史路线回收通知；按规则收尾释放。
- 需要改官方执行器、其他仓库、共享环境、未授权路径或他人进程。
- C 无候选通过 clean 门槛；结果与假设严重矛盾（如边界改善却稳定降低成功率），先分析报告，不能改协议救分。

任何停止均保留既有数据；不删除、不覆盖、不重启旧协调器、不清 DB、不 force push。每次可审阅的小改动提交解释“改什么、为什么”，仅提交代码/文档/小型统计与 manifest，不提交 checkpoint、原始视频/图像或大结果。

## 10. 与原假设的差异、未知与审核问题

1. 代码 t 方向与论文 τ 相反；Euler 为负步长，且只有初始噪声。符号、BF16 时间网格、原位 noise 是首要正确性风险。
2. 固定 policy_seed 不是固定噪声；grad 开启会换 MoE 内核。严格零引导恒等与真实闭环内核控制必须分别保留。
3. H50 实际内部为55维，只有14个有效维；bounds_99_woclip 不裁剪。夹爪底层裁剪在插值之后，**缓存语义待审核选择**（第2.4节）。推荐 A_sent，不擅自新增策略 clip；若坚持高层clip则需重建全部基线。
4. 现有 state 是 drive target；click_bell 的“夹爪抖”未必是开合频繁，也未证明单帧歧义是因果。RTC 可能延续错误意图、阻碍纠错，尤其 randomized 感知错误不能靠连续性保证解决。
5. 真实大 beta 在10步Euler/BF16下不能保证重叠误差近零，甚至可能发散。解析测试近零；真实采用用户明确的20%硬线、50%排查线。是否另要求真实近零，需要明确阈值，不能硬覆盖伪造。
6. 选中额外任务主要有 k 敏感证据，未全部完成逐视频抖动确认；在 A 前固定 pilot/分类规则及 manifest。现有 NPZ 是否满足连续 pair 需逐项校验，必要补采已列预算。
7. fused MoE backward、prefix cache 是否可安全detach、实际显存/耗时、夹爪越界频度均未GPU验证；任何修复不能暗改原始基线精度/attention/flow步数。
8. 配对seed探索评测与正式比赛评测有差别；查阅了仓库冻结规则入口及仿真规则。RTC/融合披露与 temporal ensemble 参赛许可需按官方规则澄清，本文不以内部探索授权宣称提交合规。无额外训练或 randomized 训练。

**本次提交后的审核请求：** 审核本设计及阶段编号；优先确认第2.4节缓存选择（保持原始执行轨迹的 A_sent，或授权新增高层clip并重新建立基线）。其余未测项按本文验收流程验证。审核前本任务停在阶段0；没有启动实现、seed发布或GPU任务。
