# History memory：设计与阶段 A 验收合同

状态：阶段 A 全部验收通过；当前方案为第11节“目标轨迹记忆”。B从原8k起步，遵守已登记资源时刻和空闲复查；详见恢复A报告与decision_log。
工作副本为 `LingBotVLA-history`，分支 `dev/history-memory`，基于 `0356e12`。
本文件取代旧 history-inference-review 的多模态建议。最新用户修订优先于旧审核中的 t−3 参考与 CI 下界 −3pp 门槛。

## 1. 目标、授权与数据边界

目标是 clean→randomized 泛化，优先改善 randomized，同时报告 clean 变化。训练、归一化只用官方 Aloha-AgileX 50 任务×50 clean episodes（2500 条，历史索引 549787 帧）。randomized 仅评测；不生成、筛选或引入 randomized 示范。新增 clean 专家轨迹仅用于获准的时间尺度验证，与训练和统计隔离。探索评测不是官方 10000 回合提交结果。

官方源码 `Competition/Code/lingbot-vla-v2` 保持原样；团队模块和补丁只应用到新运行副本。不得修改 RoboTwin 底层执行器。H=50、flow=10、同步执行，关闭所有策略侧块间融合、平滑、RTC、插值。不得覆盖旧产物、修改其他 agent 仓库/目录/进程。

## 2. 已核查的模型与数据事实

源码路径前缀 `Competition/Code/lingbot-vla-v2/lingbotvla/`：

| 问题 | 代码事实与证据 |
| --- | --- |
| state 位置 | `models/vla/lingbot_vla/modeling_lingbot_vla_v2.py:475` 定义 state_proj；继承 `modeling_lingbot_vla.py:1126` 的 embed_suffix。state 在动作专家输入，不在 VLM prefix。 |
| 投影 | 原始 14D 关节/夹爪经机器人配置映射到 55D，Linear(55,768)，含 bias，共 43008 参数。动作 Linear(55,768)，与 flow 正弦时间编码拼接后 Linear(1536,768)→SiLU→Linear(768,768)。 |
| 顺序 | prefix：三相机图像及边界→语言→8 current query→8 future query；suffix：1 state token→50 noisy action tokens。future 图像只供训练教师目标，不是推理未来输入。 |
| 掩码 | `utils.py:64` 分块掩码；prefix 不能读 suffix，state 不能读 action，action 双向并能读 state/prefix；future query 可见性还受 block_future_depth_to_action 等配置控制，保持现有配置。 |
| 位置 | Qwen3-VL 多轴 RoPE（mrope_sections [24,20,20]），suffix 位置由 `_build_full_position_ids:741` 延续 prefix；不是新增 learned 时间序列位置。36 层，VLM 2560，expert 768，Q32/KV8 heads，head_dim128。 |
| 缓存 | `sample_actions:920` 每次 past_key_values=None 建 prefix KV，在本次约10次去噪中复用；不是跨推理调用缓存。state/history 属于 suffix，每个 flow step 重算专家层；AdaNorm 依赖 flow 时间，不能缓存 suffix KV。历史输入编码可每次请求算一次。 |
| 数据 | raw HDF5 含逐帧 endpose/{left,right} [T,7] (xyz,wxyz)、joint_action/vector [T,14]、图像等。LeRobot parquet 按 episode/frame 取样；转换 action[t]=raw_joint[t+1]，训练末端姿态当前帧应为 raw[t]。必须验证结尾截断和索引，不用行号跨 episode 取历史。 |
| 实测与目标 | RoboTwin endpose 为实测末端世界系位姿。joint state 接口有 drive target 与 real qpos 两种；不能把 drive target 当实际末端位姿。 |
| 执行 | 外层 take_action 接收一行14D，内部 TOPP 和多次1/250秒物理步；示范 dense 记录约每15物理步且有段首尾重复。一次外层动作不等于固定物理时间。 |

离线完整轨迹可截历史窗口，但训练/在线记录时间尺度尚未被证明一致。这是本方案最大未决点，单帧歧义是待验证假设，不能预先称历史“直接消除”失败。

现有完整 8k DCP 位于远端 `R/checkpoints/train_clean_50k_mbs16_resume1000_20261015/checkpoints/global_step_8000`，R 为部署路径配置中的项目根。7k/9k 同父目录。约49GiB，包含 model、optimizer、8 rank extra_state，不能只恢复 model 冒充完整续训。

既有训练：8 GPU，mbs16/accum8/global1024，BF16，Muon，seed42；LR 1e−4→5e−5，cosine horizon50000（不随停止点改变），8k LR约9.69e−5；routed expert 倍率 sqrt(8)。数据 clean100%/randomized0%，各任务按帧拼接采样，不声称均匀任务配比。历史日志约17.05秒/step，1k→9k约38.43小时，最初1k约14.54小时。

## 3. 原实测位姿方案（已由第 11 节的后备方案替代）

采用 N=10，均匀 stride3，历史 t−3,…,t−30，**参考为当前实测 t**。训练 t=HDF5 第t帧，与当前 observation/state 配对；在线 reset 后记录初始实测 pose 为0，执行完每个外层 action 后追加一次 pose，最新记录即 t。块首观测不能重复追加，buffer 必须每回合清空、每客户端隔离。被成功条件提前中断的最后一个 action 标记 censored，不用于完整步时间验收。

每只手的输入：

- 平移 Δp_i=p_i−p_t，在固定基座坐标轴下表达，保留重力方向，不使用末端系 R_tᵀΔp。
- 旋转 ΔR_i=R_tᵀR_i，6D 为旋转矩阵前两列按列拼接。
- 双臂共18维，加相对年龄 −offset/30 共19维/帧。年龄是记录步，不能未验证即换算秒。
- 不加入绝对 anchor、夹爪命令、历史预测动作、历史图像。

原始 endpose 是世界系，必须按机器人固定 root 的旋转转换为基座系差值；基座原点平移会在差分中抵消。世界与基座坐标轴若一致才可直接相减；部署记录 root 旋转，分别处理双臂。旋转相对量对共同基座变换不变。randomized table_height_bias 范围约[−0.03,0]米，机器人root固定，桌子/目标/相机随环境变化；去掉绝对项消除共同平移偏置，但不保证接触动力学与轨迹形状不变。

网络为 Linear(19,32)→SiLU；10帧按近到远拼接→Linear(320,64)→SiLU→Linear(64,768,bias=False)。共70336参数，**仅最终层零初始化，不加零门控**。超过原 state_proj 的43008参数，但远小于6B；时间额外输入权重仅32个。输出残差加到 state_proj(state) 上，不新增 token，不改变注意力/位置。零向量新 token 会改变 softmax 分母，不能用它声称原始输出一致。

归一化：全部原始 clean 轨迹中 t≥30 的有效帧，新18维表示按每个特征（跨时间槽）计算总体 mean/std，std 下限1e−6；年龄不标准化。记录清单/hash/计数/常数维，排除填充值、无效帧、新收集验证数据。噪声只用于训练，在原始 pose 上加截断3σ的位置1mm/旋转0.5°扰动，再构造相对量；统计用无噪数据。暂不加大噪声，因为已去除共同高度平移，过大独立扰动会污染近端速度。

训练整体 history dropout40%，逐样本决定是否执行分支；丢弃直接旁路，残差严格为0，不能把全零历史送编码器。t及十个历史点均有效才启用，否则训练旁路；开头0…29步旁路。不以重复首帧掩盖缺失。

评测历史模型时：t≥30缺少字段、缺失窗口或错误索引立即报错，不能静默旁路；前30步允许旁路。显式 off/shuffle 诊断模式单独标记，不把缺失传输当诊断。每回合记录实际使用历史推理次数、总推理次数及比值；对照模型不要求历史。关闭历史恢复的是相同历史模型当前主干的无残差行为，不保证训练后等于未续训的8k权重。

## 4. 阶段 A：先验证时间与正确性

### 时间尺度硬门槛

1. 对照真实 collector、转换器、评测客户端，证明每次外层 take_action 消费(50,14)的一行，并追踪 raw[t]、action[t]=raw[t+1]、在线第t条pose的对应。该结构证明不替代物理尺度验证。
2. click_bell、lift_pot、move_can_pot 各3条 clean。发布数据无 seed.txt/场景初始化信息，episode编号不是场景seed。使用获准的官方 clean 两遍专家流程收集已知seed验证轨迹（保留缓存，不调用删除函数），记录 seed/plan/scene/runtime/assets hash；不进入训练。先尝试同seed精确重建，再按记录目标通过现行未修改 take_action 回放；逐步读取实际 endpose。
3. 同索引比位置欧氏误差、旋转测地误差；训练发布示范、新验证示范、回放分别报相邻步位移 median/P90/P99、直方图、30步累计路径及净位移。检查 t 与 t−30 显式对齐。新采集可在外层只读观察记录段边界；旧数据无边界标签，只报重复pose/候选边界敏感性，不能宣称真实边界率。
4. 成功时官方执行器提前返回，使用共同完整前缀≥40步，click_bell需覆盖完整下压。被中断动作及后续抬起标注删失；不改成功判定以补录动作。短前缀/未完成下压的样本保留并说明，按预定seed顺序尝试替代，不能将只验证lift/move说成通过bell下压验证。若无法获得bell有效下压，停下上报。
5. 调查报警阈值预登记：pose P90>5mm或2°，P99>10mm或5°；位移分位差>max(1mm,参考20%)，30步尺度差>max(5mm,参考20%)。不插值、DTW、重采样来制造对齐。若同seed重现失败可报告原因与统计比较，但不自动通过；索引不对应或明显尺度不一致立即上报，不启动B。
6. 对原始 clean click_bell 等统计下降/上升持续记录步数、阈值/区间及不确定性；若典型总阶段>30，说明N10×3覆盖不足。后续对照可用{1,2,4,8,16,32}或更长窗口，本轮不擅改窗口。

### 模型正确性与梯度

固定输入、初始noise、dtype、device、内核，先测8k自重复，再对比8k与未训练历史模型的完整50×55规范化输出及50×14物理输出，逐元素最大绝对误差。FP32规范化≤1e−6，BF16≤1e−3，并记录物理单位误差；失败不得放宽阈值。历史有效/无效/dropout/缺字段和跨回合reset单独测试。模型一致性未通过立即停下。

小数据优化记录第1/10/50步，最终层离开0、上游初始梯度为0是预期，之后必须有限且非零。训练全过程记录每层梯度范数、最终层范数、历史有效率/丢弃率、残差范数/state_proj范数的mean/P95/max。历史随机数流独立，不改变主干flow噪声与数据顺序。保存恢复检查新分支、单独优化器/调度器、data/RNG，不将A试跑权重作为B起点。

## 5. v2 仅可行性分析

本轮不实现历史图像：只用本体历史有减少外观域差异的潜在优势，但仍须实测。两时刻(t−10,t−30)×三相机，若每图merged grid为16×16，则新增1536视觉token（按实际grid重算，非固定事实）；相对51 token expert很昂贵。可缓存冻结ViT特征，再每图压4–8 tokens，共24–48 tokens；需单独训练空间压缩与年龄/相机标识。跨调用复用VLM KV必须处理新旧prefix顺序、mRoPE位置、相对年龄和可见上下文改变，不能直接拼接旧KV。缓存静态ViT特征比缓存上下文KV更可控。单帧图像缓存不等于历史记忆。

## 6. 阶段 B：历史续训与复用 baseline 对照

同一完整8k→10k，各2000步，固定10k最终比较，两组9k/10k完整保存。原参数/优化器/调度器/data/RNG严格恢复，旧checkpoint缺CUDA/Python/NumPy RNG的局限披露并为两组一致初始化。主参数Muon不包含 history.*；历史独立AdamW(beta .9/.95,eps1e−8,wd0)，LR=当步基准LR×10，前100新增步线性预热，不叠加expert倍率。必须纳入分布式同步/裁剪/保存/恢复，不用strict=False吞掉旧参数漏载。batch、clean样本及顺序、步数、auxloss、全模型解冻设置均相同。调度horizon50000不改。

**2026-10-20 04:45 UTC 用户修订，取代上段的重新训练对照要求：** 对照复用既有 baseline10k：`/mnt/cyh/lingbot_vla2_resume9000_20261017_123458/run/checkpoints/global_step_10000`。该权重由同一 baseline 8k→9k→10k 延续；8GPU、mbs16/accum8/global1024、Muon、BF16、seed42、LR及50000 horizon一致。clean manifest与原state normalization分别SHA256 `4db6ec3ff129ae693f0240f9aae21412924fd4b98dc8edf32b166155ce198925`、`bccf8d00c0bae955802c9d9522383b8f38761e568af6a49852b64184f095a4bc`，与本轮逐字节相同。C/D中`control10k`从此专指这个旧权重，统一使用本路线的推理内核、H50/flow10/k、观测、录像和种子协议。

旧对照在9k重启，保存的RNG仅Torch CPU；没有证明它与本轮历史组8001起的batch顺序/flow随机状态逐步相同。因此报告称“复用旧baseline10k对照”，不能继续称严格随机配对续训。本轮原对照约9710步停止；其9k、日志、资源费用全部保留，不作为最终模型比较。新状态文件只适配既有训练证据，不伪称本轮完成10k。

训练健康比较从原TensorBoard提取8001–9000和9001–10000的全部2000步原始标量，保留来源文件SHA与float32精度；缺失、重复或非有限值拒绝导入。按相同100步窗口与1.5倍阈值监测历史组，不用插值或伪造值补足已停止的新对照。阶段B最终曲线分清旧baseline与保留的新对照诊断记录。

## 7. 阶段 C/D 与预登记分析

C固定6任务：click_bell/click_alarmclock有k敏感或抖动证据；lift_pot/move_can_pot为长阶段；press_stapler/stamp_seal为接触控制，后两者不宣称已证明抖动。
主实验2模型×6任务×k{20,35}×{clean,randomized}×20=960回合。

C clean门槛采用最新修订：历史−无历史的配对95% CI不完全低于0（上界≥0）且点估计≥−5pp。不再使用CI下界≥−3。通过者优先randomized增益最大；增益差无显著差异取35。无配置通过仍以k35进入D，报告clean风险。20胜出追加两设置k10共480回合，同样过clean门槛且randomized增益显著更优才采用10。

依赖诊断只在选定k，off/shuffle各6×2×20，共480。shuffle置换10个过去帧内容、保留当前参考t和各时间槽年龄；不混入未来或别的回合。相对于无历史对照低≥10pp且配对差CI排除0才触发过度依赖预警；继续D，预算允许时新增dropout60%同起点2000步历史组；相对历史模型自身下降仅说明确实用到历史。

C等待RTC共享 `shared_seeds_v1` 六任务×两设置×20清单路径及SHA256，不自建替代。核对 plan_success && check_success、已修正指令assert回退的来源，报告与r001索引10–29、RTC A及D重叠，click_bell clean尽量相同。r001旧sha `016cb2f3a423cf1c533806af377b8e661bb916bfdb79d6f3e02dd82c5fc3f22f`，仅凭selection字符串不能认定新有效性规则已核验。

D为2模型×50任务×2设置×10=2000，冻结r004（sha `e94062541d6253dacfa96d9181f1de406d198979f7c71b25777ba2af679a1468`）。分别报告clean/randomized成功率、95% CI、配对差和检验；不合并设置。不显著只称“未检出退化”，不作非劣性证明。额外报告排除C六任务后的44任务敏感性结果。若选定k已有相同r004原8k结果，核对dtype/内核/筛选/场景hash后做历史、续训对照、原8k的三方配对；不混用不同协议结果。

每episode一行CSV，保留status/seed/scenehash/precision/kernel/history计数。valid-only成功率与invalid_env/runtime_error分别报告；相同任务seed完整有效配对，1000次以task×seed为配对单位的总体bootstrap(seed20261017，与原k消融代码一致；任务内分层CI另作敏感性分析)，exact双侧McNemar，保留分母。≥200已运行episode后runtime_error/(valid+runtime_error)>2%时诊断基础设施，修复后在新时间戳目录重跑受影响组，旧记录保留；invalid_env不混入。

randomized失败录像按{感知/找错目标,干扰物误导,位置偏差,抖动/意图反复,其他}分类，尽可能盲标，不确定归其他；比较数量和占所有episode比例，不以失败内占比代替总量收益。

## 8. 资源、预算、停止条件与采纳情况

用户授权自主寻找空闲A100、时间不限、新共享存储/mnt/cyh；本次候选B6/lyg2112、B7/lyg2120。2026-10-20本轮复查均8×A10080GB无compute apps，B6显存0/B7约5MiB每卡；可用4153636028416 bytes，约3.78TiB。每次使用前复核，不把瞬时空闲当资源预留。新时间戳目录独立，启动B前再核验≥300GiB。四个完整checkpoint约196GiB。

| 阶段 | GPU小时估算 | 状态 |
| --- | ---: | --- |
| A 时间尺度/一致性/小训练恢复 | 12–24 | 已通过，见恢复A报告 |
| B 历史2000步+已发生的停止对照费用 | 165–195 | 历史继续；04:45 UTC起复用旧baseline10k，对照已停止 |
| C 960主评测+480诊断 | 90–130 | 共享清单索引10–29已审计，B完成后运行 |
| D 2000回合 | 120–170 | C就绪后选择k；C清单未就绪则先k35 |
| 同内核原8k基线1000回合 | 60–85 | a7预先运行k35 |
| 合计 | 507–689 | 含停止对照已发生费用、长回合超时后的原8k全组重跑；估算，不是实耗 |
| 可选k10追加 | 30–45 | 触发后重估D耗时 |

B历史组按8卡约10小时；对照已有约8.25小时不能从费用中删去，停止约节省11–15 GPU小时。C按新观测吞吐保守估算，实际用资源审计修正。

20:58UTC前46个原8k有效回合的clean耗时中位134秒、randomized336秒，均包含初始化、逐执行步观测和录像。当前仅覆盖队列前部任务，不能外推为全50任务真实均值；为避免沿用偏低预算，表中已上调保守范围。保持两组相同观测/录像协议，不为吞吐改变执行器、记录频率或动作融合。已授权时间不限，按实耗继续更新。

审核所有必须项已纳入；建议全部采纳：相对当前t、基座轴平移、10倍历史LR+100步warmup、1mm/0.5°噪声、C共享seed、D排除六任务及可比8k对照。无未采纳项。原t−3 anchor、末端系平移、绝对位姿及旧clean门槛全部弃用。

故障按第10节和decision_log的最新自动规则处理，不等待人工审核；一致性、梯度、恢复阈值不得放宽。资源冲突等待对方当前episode结束，不终止别人；需要修改执行器或其他仓库时改用隔离替代方案。当前仍未声称训练完成或成功率提升。

## 9. 阶段 A 执行更新（2026-10-20，暂停）

[暂停报告](../Results/history/stage_a_20261019/README.md)记录全部实测、CSV与图。9个预定task/seed组合中7条回放、2条专家无效；所有回放初始场景精确匹配。lift_pot/seed1与2左臂位置P90为8.50/7.98mm，超过预登记5mm阈值；click_bell三条均被官方成功早停截断完整下压。触发硬门槛后停止新增实验与模型接入，**不启动B**，尚未补足每任务3条有效回放。

已实现独立history组件和5项CPU测试（不是8k完整动作一致性），clean归一化读取全部2500条，549787训练帧中474787帧有效。训练和真实推理客户端尚未接入，不能宣称v1完成。编码器噪声/日志、分布式优化器恢复及真实8k一致性验收仍待完成。

50条bell轨迹的运动学估计：下压运动median11/P90=12步，运动下压到抬起结束median19/P90=20步；包含准备停顿则P90=49步。保留v1窗口30，长阶段后续建议对照60步；这些是阈值估计，不是接触真值。

发现两项调查限制：现行collector生成的HDF5为新版state/action schema，已从保留原始pkl生成不重采样的验证视图；新轨迹dense-action观察器对lift双臂路径覆盖仅41.9%，边界指标已明确为部分观察而非完整边界率。未更改官方执行器。须先审核lift误差诊断与bell验收范围，不能以“未报警的位移分布”覆盖已报警的逐步位姿误差。

## 10. 自主恢复指令（覆盖第8/9节停止与审核流程）

用户已取消所有人工等待检查点，要求依[decision_log.md](decision_log.md)的自动诊断/回退/训练故障/评测规则持续推进。bell无需覆盖成功后的完整下压；实测历史无法确认一致时改为目标轨迹记忆。A通过后自动B，C未通过也按预登记k35进入D，风险必须披露。此前暂停记录保留，不能误读为当前仍等待批准。

## 11. 当前实施方案：目标轨迹记忆（2026-10-19 19:43 UTC）

两轮简单、通用的实测位姿索引补偿未能通过全部轨迹，按用户情况3启用后备方案。输入不再是实测末端运动，报告统一称“目标轨迹记忆”。

- t 是已完成外层动作的计数；训练current是HDF5 joint_action/vector[t]，action[t]=raw_joint[t+1]。在线reset记录当前drive target为0，每个外层take_action返回后从get_obs读实际drive target并追加，块首不重复追加。绝不记录尚未执行的预测块后缀。
- 取双臂12个arm目标（14维向量索引0–5、7–12，不含归一化夹爪命令），每帧q[t−offset]−q[t]，offset=3,6,…,30，不做角度wrap；六个零填充维和年龄−offset/30组成19维。目标空间没有世界/末端坐标变换；不能声称它对桌面高度变化严格不变。
- 编码器、state token残差位置、40%严格旁路、前30步缺失策略不变。噪声改为历史关节目标0.002rad、截断3σ，current t无噪声。独立历史RNG不消耗主干flow/data随机数。
- 全2500条原始clean episode重算统计。逐帧核验processed state=raw[t]、action=raw[t+1]，误差≤1e−6。549787训练帧，474787有效历史帧。验证回放和randomized不参与统计。
- 小历史模块在FSDP主干之外复制，手动all-reduce历史梯度、联合裁剪；保持8k主干Muon/DCP参数映射不变。history encoder、AdamW、独立RNG、updates和归一化SHA写入全部8个rank extra_state；恢复缺历史组件只能发生在原始8k bootstrap。

原实测输入误差/阶段统计/两轮补偿证据见[恢复A报告](../Results/history/stage_a_resume_20261019/README.md)。未完成逐任务3条有效实测回放不再作为后备方案的门槛；后备仍须通过结构、统计、模型、梯度及完整恢复验收。

## 12. 推理可重复性修复（2026-10-19 19:54 UTC）

8k原生robby MoE的FP32原子累加导致固定输入/噪声的自重复误差：完整输出最大FP32 0.00773096、BF16 0.046875；原v4失败报告保留。单层真实输入十次重复也复现FP32 3.05e−5、BF16最高0.001953125变化。

隔离修复只将down GEMM结果写到各top-k slot的FP32缓冲后按slot顺序相加，保持路由、矩阵tile、gate/up、激活、中间精度不变。不是改变成功判定、seed、执行器或动作平滑。修复位于History/deterministic_moe.py，官方源文件保持原样。训练仍走原训练内核，不受影响。

三个任务真实观测×FP32/BF16的8k自重复、原embed_suffix与零历史分支的完整50×55输出、50×14物理动作、suffix embedding最大差均为0；阈值仍为1e−6/1e−3。后续所有C/D模型使用此同一固定顺序内核，在看到成功率前冻结。旧8k原子内核结果不直接当可比基线：D追加同seed/k/新内核的原8k1000回合后才能三方配对，按20:58UTC吞吐修正额外约60–85 GPU小时。原始消融仅作历史背景，单独列出内核差异。

B历史重新从原8k起步，A试跑不计入训练预算；对照按第6节最新用户指示复用旧baseline10k。当前吞吐约17秒/step，第8节总预算507–689 GPU小时，包含本轮已停止对照费用及原8k完整重跑约60–85 GPU小时（不含触发的k10、D补测或dropout60%组）。阶段报告持续更新实耗，不能把估算当完成量。

## 13. 评测基础设施修正（2026-10-20 04:16 UTC）

旧原8k评测中三条长任务在仍正常推进至约1600/1700动作时被1200秒墙钟上限截断。为避免valid-only因长回合截断产生选择偏差，旧组在当前episode结束后drain并完整保留，原8k在新目录重跑全部1000条冻结场景；新C/D统一7200秒设施防挂上限并写入plan.json。官方动作步数限制、seed、执行器和成功判定不变，不把已完成幸存者拼入重跑组。最终三方比较仅使用同一新设施版本；旧记录和额外GPU时间独立报告。不是改变2%报警阈值，而是提前修复已定位的执行问题。

## 13. 失败录像分类

按[审阅约定](failure_review.md)对最终选定k的randomized有效失败回合匿名分类，保留逐回合注释和证据动作步。抖动/意图反复需检查连续动作帧，不能仅据全程稀疏截图。报告五类数量、占全部有效回合比例及低置信度数；可见行为不等同于内部意图或感知的因果解释。
