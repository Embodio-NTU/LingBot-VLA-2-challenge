# RTC 决策日志

## 2026-10-20：审核后执行规则（D001）

用户批准阶段0设计并取消后续等待审核点。缓存最终交给 `env.take_action` 的高层块，再归一化；不前置官方裁剪，不重建基线。增加正逆变换回归。硬测试最多3轮；真实下降20–50%自动比较beta5/10，低于20%最多两轮修正；仍失败则移除RTC、继续组合基线。跨内核筛查失败保留控制。NaN组按beta/2、继而1新目录重跑。异常率>2%且n>=200修复重跑。预算超30%依用户顺序削减。clean门槛为CI上界>=0且差值>=−5pp，不证明非劣性。

编号统一回用户最新执行表述：A快速验证、B参数、k37复核、C全量（设计文档的D）。先8k全部条件、中报后7k/9k；不再设置等待审核点。所有阶段报告知会用。

## 2026-10-20：资源修正与初始核验（D002）

用户最新明确排除B6/B7，替代此前借用许可；两者仅被只读检查，未启动任务或创建目录。a3/lyg2084 GPU1–7空闲，GPU0约28GiB未知占用保持不动。只在已验证的空闲GPU上运行。a2主机密钥变化，跳过，不修改known_hosts或绕过验证。其他remote继续只读发现。

协调文件原先不存在；在用户指定 `/mnt/cyh/lingbot-coord/resources.md` 创建本路线登记，发布共享seed路径。共享seed v1优先；原r004首10与case保持不变，新增seed按当前官方专家规则筛查，不复用缺乏当前规则标记的历史额外case作为验证证据。

## 2026-10-19T19:50Z：资源、筛选启动与实现（D003）

按用户修正不使用B6/B7。a3 GPU1–7重新核验空闲后启动专家筛选；GPU0未知占用不动。a4/a7 GPU空闲但已知路径没有RoboTwin，尚未提交GPU任务；B3/B9高占用，B8 GPU1高占用，不使用。协调文件在a3上因UID不同不可写，但a4同一chenyuhong账号UID3122可以追加，已经登记，不改所有权/权限。

共享seed单样本测试：a3 GPU1 click_bell clean raw seed10 valid（20261019T193951Z目录）。批量启动两次在发起仿真前失败：第一次远端环境变量提前在本地展开、第二次独占创建目录保护；均保留日志，不计作seed。实际运行 `/var/tmp/chenyuhong/rtc-seed-v1-20261019T194525Z`，PID393794，代码独立 `/var/tmp/chenyuhong/rtc-seed-code-20261019T194525Z`，计划发布 `/mnt/cyh/lingbot-shared-seeds/20261019T194525Z`。任务内按raw seed升序，保留r004前十。第一轮已有7个筛选结果，无策略评测。

独立RTC模块只调用官方模型接口，不修改快照或执行器；ΠGDM按代码负时间方向使用v−λg，W只用一次，prefix no_grad；全部正确性门槛与真实连续推理验收完成前不进入A。

## 2026-10-19T20:02Z：硬测试第一轮（D004）

12个CPU测试11通过，outer inference_mode边界失败：cotangent在detach前被autograd临时记录，导致inference tensor不能保存到backward。修复为no_grad内构造cotangent，保持同一VJP公式与阈值。真实codec测试初次未进入数值断言：测试脚手架用SimpleNamespace漏掉模型配置默认max_action_dim；改用部署同一LingbotVLAV2Config。后续以第二轮新日志记录，不覆盖第一轮。

本轮再次只读核查：a1/a4/a5/a6/a7有空闲GPU；其robotwin2共享链接指向不存在的本机/var/tmp安装，未视为仿真就绪。a4可用既有lingbotvla环境做CPU测试/模型profile；不更新环境。B6/B7不使用，a2主机密钥异常继续跳过。a3正在筛选，不抢占。

## 2026-10-19T20:05Z：CPU门槛第二轮通过（D005）

12/12单元测试通过。真实FeatureTransform/部署norm往返也通过：14维有效索引0–11、28、29；原始与融合块round-trip最大绝对误差均2.384185791015625e-7（门槛2e-6）。padding不可能从14维物理块反推，比较明确仅有效维。第一轮错误已修复，没有放宽阈值、硬覆盖或改执行器。远端证据 /var/tmp/chenyuhong/rtc-correctness-20261019T2000Z/{unit-round1.log,unit-round2.log,codec-round1.log,codec-round2.json}。

下一步a4 GPU1做真实模型内核回归/性能测试；合成观测仅用于内核和性能，不用于真实连续pair验收。真实pair仍需从基线闭环补采。复核本地保存的论文HTML公式2–5，与当前负时间符号/标量lambda/soft mask一致。

## 2026-10-19T20:24Z：真实模型内核与性能（D006）

a4真实8k模型测试完成。同grad dispatch的原始Euler与RTC零引导逐元素相同；重复grad调用相同；beta0输出不依赖target；fast-path速度重放与原Euler逐元素相同。原始inference-only Robby MoE自身固定噪声重复调用不逐元素一致（诊断最大约0.046875），不改该路径。fast与grad筛查失败：有效维max_abs=0.0087890625，2元素超过原阈值。按用户规则保留A/C的grad_zero组，并将RTC对grad_zero作为同内核方法归因，不把RTC对original差值全部归因于引导。

每条件warmup2、测量10次：原始中位1.2562s/P95 1.2594s，grad_zero 1.6716s/1.6781s，RTC 3.0619s/3.0697s；峰值allocated分别12.2327/12.7197/12.7197GiB。RTC额外约1.806s（2.44倍原始采样）、0.487GiB。100次连续RTC调用的活跃分配恒为12973322240字节；初次带逐步审计调用NaN/Inf均0，重复性能段未开启逐步审计，不能声称对全部重复段做过逐tensor非有限计数。测试观测是合成图像，仅验证内核/资源，真实门槛另测。

a7/lyg2111在已知旧安装路径通过render probe，GPU1在新采集smoke目录使用；旧仓库/安装/录像不修改。固定三任务两设置各3回合的真实基线采集计划，先运行一回合smoke验证新记录器与反馈协议。原始路径仍调用原模型sampler；额外观察器只记录速度，不改变输出。a3仍占GPU1–7筛seed；B6/B7禁用。证据根及完整JSON在Results报告中列出。

## 2026-10-19T20:39Z：a7冲突收尾与真实样本冻结规则（D007）

发现协调文件历史路线20:24Z登记a7全卡，本路线此前空闲探测后在20:30Z启动18回合采集，两者并发。20:31:39Z在本路线新目录设置STOP，停止新episode，当前episode自然结束后仅释放自己创建的server；不停止历史路线进程。已向协调文件追加冲突事实、a7不再提交、a6/B1 GPU1–7的新预留，a6/B1仍需渲染验证与启动前重新核查。不使用B6/B7，所有GPU0未知占用不动。

保留已完成原始基线回合，剩余相同固定job迁移至新目录；冻结器必须核对最初18个task/setting/seed集合完整、无重复，不因为成功/失败或RTC效果选样。每episode至多5个pair，按全部连续pair索引均匀分位（含首尾）固定；所有原始pair保留。manifest与各推理点NPZ/JSON的SHA256冻结后才运行RTC。聚合先pair平均到episode，再task-setting等权，1000次episode-cluster bootstrap，RNG20261017；同时报告RTC对原始和grad_zero，后者用于同内核引导归因。primary重叠加权MSE和边界RMSE均依用户自动门槛判断。

## 2026-10-19T20:52Z：seed发布、基础设施异常与新采集（D008）

shared_seeds_v1已完成：1160 case，hash cd56ca2ec4038f21d632d539043143636fb5e776fb82194f786c0a485b2e6ae3，所有SHA256SUMS验证通过并只读，协调登记完成。历史路线需要六任务indices10–29，故在独立20261019T204150Z目录追加v1p1（原v1全部前缀不变），不启动全面v2。其正在运行的脚本provenance.base_sha256误写原r004常量，valid_seeds的base_sha256正确；本地已修复后续版本，发布后将以独立校正文件说明，不覆写原产物。v1候选错误审计无CUDA类基础设施故障；专家NoneType/target_pose错误按既有筛选协议保留并披露。

a7固定18回合已完成13、未提交5，全部原记录保留。跨节点直连认证不可用，不改变SSH授权、不经RBS中转大资产，因此a6在新目录完整重采同18。a6回合00003在CuRobo初始化get_unique_nodes触发CUDA index out of bounds，发生在首次推理前；旧脚本将其写为invalid_env，该原行不改，语义应为runtime_error。发现后STOP阻止新episode，当前episode自然收尾，gate等待器退出，不把不完整集合送入验收。不计作RTC硬测试或真实门槛修复轮。

新代码将CUDA/import/hash/protocol错误明确记runtime_error（无论是否已开始推理），scene重建不匹配记invalid_env；fixture配置遇任何非valid结果即停派发。未修改官方执行器、成功判定、seed、环境。B1同一randomized click_bell seed0完整烟测通过（66步、2次推理、valid/success1、99.06秒），证明此前失败不需替换seed。接着在B1新目录重采完整同18回合；不挑选旧试跑成功回合拼接。B6/B7禁用，a7留给历史路线，GPU0不动。

此前部分目录标签由手工命名，与精确启动时间可能相差数分钟；进程controller.started、文件元数据及UTC日志为实际时间证据。今后标签统一由datetime.now(timezone.utc)生成。

## 2026-10-19T21:03Z：统计验证与真实门槛等待（D009）

本地复用AntiDataGen既有numpy环境，不改共享环境。统计与gate汇总6项测试通过：已知exact McNemar、task等权、scene跨checkpoint聚类、缺失/异常/重复/hash防护、clean门槛、gate beta与每pair每种内核10步覆盖。B1真实单回合smoke成功导出episode CSV及JSON报告；该1/1退化CI仅用于验证导出，不作性能结论。后续组不静默保留重复重跑结果。

B1完整18回合已有13 valid；在独立rtc-real-gate-20261019T210154Z启动等待器，完整后冻结并运行beta5，未提前进入A。a6旧回合00009仍在初始化，STOP已禁止新任务，等待既定1800s超时；不按旧PID终止未知进程。v1p1六任务扩30仍在筛选。B6/B7禁用，a7留给历史路线。

## 2026-10-19T21:05Z：替代节点就绪与超时处理（D010）

a1/lyg2051与a5/lyg2056在既有仿真安装通过headless physics/render probe；a5 GPU1未知负载不碰，两节点GPU0均排除。本地盘各约33GiB，先跑单episode smoke并根据产物增长限量派发；不搬大资产经RBS。B8/a4无已知本地仿真安装，不复制或更新共享环境。

后续worker对episode使用独立进程组；1800s超时只终止自己创建的episode组，保留timeout.json，明确runtime_error并停止新派发。不覆盖任何原结果；a6旧run仍按其原代码等待自然超时。此修正防止shell超时留下仿真子进程或错误缺失分母。

## 2026-10-19T21:12Z：任务冻结、派发与选择工具（D011）

新增阶段A/B/k37复核/全量C的冻结job生成器，所有任务保持manifest首N seed与case SHA256，固定调度shuffle RNG20261017，不改变各episode模型seed0。A为2160回合；仅RTC追加k10。B仍至多六组，若真实门槛选beta10则网格为{1,5,10}×{0.5,1}，不超过10。选择函数遵循clean门槛、randomized配对差和无显著差时clean/边界/耗时顺序；A的k10用original35参考，同k方法归因另报。选择结果是探索集决策，不作确认性非劣结论。

派发器只在新私有目录写代码与任务，排除B6/B7/a7，启动前重新读hostname、GPU、磁盘与协调记录。a1完整同seed smoke valid/success1，a5完整smoke因/dev/shm资产链接缺失runtime_error而停止；不修共享安装、不在a5提交A。B1 fixture尚有最后一回合运行，真实gate仍等待，没有A策略结果。

## 2026-10-19T21:15Z：真实门槛未达标，受限复测（D012）

B1完整18/18基线回合冻结40 pair，manifest SHA256 d5b0bb3a289e7f8deae2ac81ca39ef0c664a968be33f0e4e2472fdc4abf33544。beta5同内核weighted MSE下降16.33%、boundary RMSE下降6.91%，两项差值CI上界均<0但不足20%硬线；NaN/Inf=0，不进入A。复核论文原式2–5（本地冻结HTML）：lambda换元、v−lambda*g符号、W一次均一致；逐pair实际e=35、输入step差、块/noise/归一化hash校验通过。初步解释为真实expert的去噪估计对噪声Jacobian弱、BF16与10步有限引导限制，尚不能作因果结论。

预先登记第1轮受限复测：保持全部40 pair和manifest字节不变，仅beta5→10（用户允许上限），其他网格、dtype、权重与模型不变。新增gate_worker显式复用fixture并核对SHA，避免重复freeze修改manifest生成时间。若仍不足20%，不放宽阈值、不硬覆盖；按自动回退完成组合基线。原beta5报告保留。a6旧run已自然退出，GPU全空，但由于初始化故障不提交新任务；a5缺失资产不提交；B6/B7与a7仍排除。

## 2026-10-19T21:25Z：真实门槛复测失败，执行组合基线回退（D013）

beta10对同40pair完成，weighted overlap MSE下降23.10%，boundary RMSE下降11.11%，NaN/Inf0；均有负paired delta CI，但边界未达20%硬线。按D012已经登记的复测出口，停止RTC条件，不扩大beta、不改变权重/dtype/grid、不硬覆盖。硬性单元与内核测试通过不抵消真实门槛失败。此轮只调beta，不声称修复已发现bug；最大2轮不是必须耗尽。详细报告Results/rtc/real-gate-20261019。

后续A为original/combined ×k20/35×六任务×两设置×20=960回合；RTC10及grad_zero随RTC移除。B的RTC参数网格不适用，记录跳过而非伪造B成功率；A选择combined k后仍做original37/combined37复核，k*按既定clean门槛与分支规则进入C。六任务不换，后三个只称k敏感泛化任务，不虚称已经视频确认抖动。无新seed替换。B6/B7/a7继续排除，计划B1+a1已通过smoke的GPU1–7；启动前再次读协调与资源。

## 2026-10-19T21:27Z：v1p1核验与阶段A小批启动（D014）

v1p1已发布、1282原始hash全部核验，1280case，新增120valid/45invalid无基础设施故障；全部v1前缀不变，六任务两设置30，协调已登记。provenance错误用独立只读校正JSON和hash附录处理，不覆写原文件，详见Results/rtc/shared-seeds-v1p1-20261019。a3筛选释放。

A960job已按v1冻结，先派8个：bell/alarmclock randomized，original/combined k20，indices0/1；它们属于A而非额外选样，剩余952不重复。B1/a1各GPU1/2，经派发器hostname/GPU/disk/coord重新核查。小批验证进程隔离及组合基线，并用于失败录像试标；rubric冻结后再发余下任务。此次小批失败不会替换seed或从A统计中丢弃。


## 2026-10-19T21:42:17.078652+00:00：试标冻结与组合基线阶段推进（D015）

A小批8/8 valid，原始/组合各2成功2失败，所有小批行完整计入A。4失败全部查看头/腕部均匀帧与疑似反复的密集帧，固定docs/rtc_failure_rubric_v1.md（SHA256 8c895d9bf438bb3b509e64cb45ed62d7f1fc8d1e4d6ade84541f6d36a60b08ed）：各1铃反复接近撤回、1闹钟停滞证据不确定。试标不声称双盲/人类独立评审；小样本不作效果结论。未观察类别不补齐，未观看录像明确unreviewed。

a3完整组合smoke valid/success1，GPU1–7已释放筛选，加入B1/a1的余下952回合派发。A精确计划：冻结v1各六任务clean/randomized前20（indices0–19），4条件original/combined×k20/35，无替换。计划SHA256 f78f455b541f8b15202da65c42db2c2b56fe7ef68a73a31dee7a9e8c9471e60e。B不适用；k37复核及clean门槛决定全量C，不把RTC门槛失败伪称RTC生效。


## 2026-10-19T21:51:27.584795+00:00：统计、恢复与磁盘保护（D016）

新增分类证据合并/全部valid分母/配对类别转移，未观看录像保留unreviewed；重复、场景/rubric/hash错配及给成功回合贴失败标签均拒绝。新增跨checkpoint统计，seed联合重采样，不池化McNemar p。7项分类/统计测试与4项collection/review测试通过；对真实阶段A小规模快照导出成功，非最终效果报告。

原控制器已正常派发A，计划只替换本地监控进程以载入恢复/单实例锁、每分钟磁盘剩余量与5GiB自然drain保护；不停止远端episode、不重新派发A、不改已有产物。恢复后重用已冻结dispatch，新增watch目录；新阶段报告/决策存在时须一致或新目录输出。预算基于原上限：A回退按960/2160缩放为51.11GPUh，review32，C两条件300、每额外条件150；超30%依用户顺序停止v2（本已停）、B缩网格（本已不适用）、去归因、仅8k。阶段8k报告先于后续派发。

## 2026-10-19T22:20Z：失败分类持续复核（D017）

阶段A继续运行，当前157/960均valid，没有NaN/Inf或运行异常；条件队列尚不均衡，不用部分成功率选择配置。批次01与02共17个新增randomized失败已按冻结标准查看多视角，疑似反复补看密集帧；加4个试标共21个。批次02中1个持续横向偏差、1个杯子倒落，其余10个因接触深度/成因不明确保留other/uncertain，不把悬停自动归为意图反复。条件元信息可见，报告明确非盲法；未查看回合继续记unreviewed，之后以完整valid分母和配对转移比较。

## 2026-10-19T22:44:28.692763+00:00：录像批次03–05与任务目标核对（D018）

阶段A持续运行，不从未平衡的局部队列选参。累计57个randomized失败已查看头部/腕部并保留帧位、视频与来源hash。批次05含3例明确操作非目标物、1例碰撞/抓持失败、8例other/uncertain；没有从邻近物体、停滞或单次碰撞直接推断干扰物误导或意图反复。核对官方move_can_pot.py：任务是把酱罐移至锅旁，保持直立/低高度且双爪打开，不是入锅；批次03“罐仍在锅外”仅为空间描述，不以此作失败判据，原冻结记录保留并由批次05说明澄清。分类非独立人类盲评；未看录像仍为unreviewed。B6/B7/a7继续排除，仅B1/a1/a3 GPU1–7。


## 2026-10-19T23:10:03.898576+00:00：录像批次06–07与篮子任务判据（D019）

累计81个randomized失败已按冻结标准复核。批次07补看3回合密集头/活动腕：1例有重复靠近撤回证据，另2例不从小幅漂移或邻近橙瓶推断意图反复/干扰。核对官方place_can_basket目标还要求篮与罐抬升、方向、距离及接触；视觉似乎入篮不能替代官方判定，不能辨别机制的案例保留other/uncertain。分类不改success。阶段A继续，B6/B7/a7禁用，只有B1/a1/a3 GPU1–7。


## 2026-10-20T00:10:06.917446+00:00：录像批次08–12复核（D020）

累计141个randomized失败已按冻结标准查看并保存证据。批次12的密集头/腕帧确认非任务包装搬运，但铃上方慢漂不满足重复反转标准；锅因碰撞摇摆也不作为策略反转证据。未能确定接触/夹持几何的回合保留other/uncertain。分类不改变success，未看回合仍unreviewed。阶段A最近593/960全valid，NaN/Inf和运行异常均0；队列未平衡，不据部分成功率选择配置。资源仅B1/a1/a3 GPU1–7；已重新查看协调，无冲突，B6/B7/a7禁用。


## 2026-10-20T00:36:20.737921+00:00：录像批次13–15与资源复核（D021）

累计177个randomized失败已按冻结标准复核。批次15补看3回合密集头/右腕帧，1例锅附近往返记录具体反转帧位；另有持续追随/操作非任务物、抓取转移掉落和碰撞倾倒。未能确认接触/深度的停滞保留other/uncertain，不改success。最新A快照693/960全valid，非有限与运行异常均0；各条件队列未平衡，不据此选参。重新核查RBS-PC网络、a3身份与协调文件，无新冲突。唯一控制器PID2768973继续运行，资源仍仅B1/a1/a3 GPU1–7；B6/B7/a7排除，GPU0不动。


## 2026-10-20T00:46:16.928229+00:00：标注可追溯修订（D022）

批次16的01e1279e89d1ceee原“长柄物”实为夹爪自身部件，密集头/左腕复核未支持明确抓取干扰物；撤回该描述，主类distractor→other/uncertain。在独立时间戳目录新增corrections.json，原labels.json及README保留。更正与原标签规范化SHA256关联，统计加载器拒绝重复修订ID、错误来源hash及episode/video/rubric身份改动；分类汇总保留修订链。正确性测试覆盖原字节不变及配对转移随修订更新。累计仍189回合，非新增一次评测或替换seed。后续汇总必须显式加载全部修订；代理分类局限在报告披露。


## 2026-10-20T01:54:17.500716+00:00：录像批次17–20与预算阈值（D023）

累计237个randomized失败已按冻结标准复核，所有汇总加载D022更正链。批次20密集核对7回合，确认1例锅旁三轮夹爪张合、3例明确非任务物操作、3例转移后杯脱落；5例其他/不确定保留原因限制。没有把正常交接、小幅漂移或邻近物体自动认定意图反复/干扰。

阶段A最新958/960全valid，非有限与运行异常均0，episode GPU小时82.7288，已超过回退A上限51.1111的1.3倍。依预登记缩减顺序：seed v2已停，B因RTC移除不适用；若通过k37 clean门槛进入C，仅保留主比较、去除归因组。是否仅8k仍按8k完整实测投影判断，不提前改动任务/seed/成功判定。资源仅B1/a1/a3 GPU1–7；协调文件无新冲突，B6/B7/a7排除。


## 2026-10-20T02:02:39.780308+00:00：阶段 A 完成与 k37 复核（D024）

A 960/960 全 valid，NaN/Inf 与运行异常均 0，83.0366 episode GPUh。combined k20 clean 76.67% 对 59.17%，randomized 均 23.33%；combined k35 clean 与原始均 84.17%，randomized 31.67% 对 27.50%，差 +4.17pp CI [0,9.17]，exact McNemar p=0.179688。按冻结选择函数选 combined k35，不将非显著结果称非劣或确定增益。完整表/配对检验/每回合 CSV 在 Results/rtc/stage-A-20261020。

原控制器已自然完成 A 并派发 480 回合 original37/combined37 复核；不重复启动。B 因 RTC 真实门槛失败不适用。D023 预算顺序继续生效。录像批次21使累计复核249/353；其余明确 unreviewed，尚不做类别收益归因。B6/B7 禁用，只有 B1/a1/a3 GPU1–7。

## 2026-10-20T02:25Z：复核字体枚举阻塞与隔离恢复（D025）

k37 旧复核在 28/480 后停滞；B1/a1/a3 各 7 个 episode 的子进程 `fc-list --format=%{file}` 阻塞于 NFS 调用，Python 等待管道，尚未写 initial_scene 或进入这些回合的策略推理。已核对当前进程树、运行目录与所属账号。02:23Z 向本任务三份旧 run 新增 STOP，让现有 worker 按既定 1800 秒超时记录 runtime_error 并释放自建 server；本地控制器已退出并保留 campaign_stopped.json。未处理 GPU0、他人进程或共享字体缓存。

修复只在每个新私有运行目录生成 FONTCONFIG_FILE（/usr/share/fonts 加本地 XDG cache）并显式设置 MPLCONFIGDIR；不加载用户/NFS 字体目录，不改官方执行器、观测、模型或成功判定。三节点独立 CPU 检查 fc-list 与 matplotlib.font_manager 均通过，总耗时 a1 0.47、a3 2.35、B1 2.61 秒。新增可命名的 review attempt，保留旧 dispatch/停止记录；7 项恢复/选择/收集回归通过。

待旧 worker 释放并重新核验空闲后，以同一冻结 review-jobs.json 在新目录完整重跑 480 回合。旧 28 个 valid 及后续异常全部保留并单独报告，不与新尝试拼接，也不据旧部分结果选 k。新结果仍必须逐回合通过原始场景 hash/容差检查。修复与旧尝试成本单列计入资源记录；B6/B7 禁用不变。

## 2026-10-20T02:47Z：字体故障最终计数与恢复确认（D026）

旧 review 三节点均退出，最终 49 有结果：36 valid、13 runtime_error（1800 秒超时/进程组退出），431 未执行。NFS 在 drain 期间恢复使部分回合完成，因此此最终数替代 D025 的停滞快照，原记录不改。旧尝试 episode 墙钟合计 11.533034 GPUh，含基础设施等待，不含完整服务启动/空闲；单列成本，不混入策略比较。证据冻结于 Results/rtc/review-font-incident-20261020。

02:42 UTC 核验旧进程全部释放后，唯一控制器在 B1/a1/a3 GPU1–7 派发 review-fontfix1，完整重跑原冻结 480 job。首次导出 9 valid、0 异常、0 非有限，原场景验证通过，后续按原 clean/预算规则推进。B6/B7 仍禁用，a7/B8/a4 历史资源不动；没有重复启动控制器或拼接旧成功回合。

## 2026-10-20T03:33Z：阶段 A 完整失败分类（D027）

353/353 randomized 失败已复核，全部 480 valid 为统计分母，177 例 uncertain，0 unreviewed；批次 27–30 新增证据与 D022 更正链一并冻结。完整数量、类别配对 CI/exact 检验、seed 转移与出处见 Results/rtc/stage-A-categories-20261020。k35 组合反复类 10 对原始 8，差 +1.67pp CI [−3.33,7.50]，p=0.754；干扰物 10 对 14，四例都转为其他失败，bootstrap CI 与 exact p=0.125 不一致，不夸大显著性。7 个新增成功来自 6 个 other、1 个反复，另损失 2 个成功；当前证据不支持“收益来自抖动减少”。RTC 未进 A，不补造闭环对比。

批次 28 锅突然不可见的案例保留 other/uncertain，无法判定物理或渲染原因，不改 status/success。组合边界接近 0 是构造性质，不替代闭环证据。此分类发现不触发改参、换 seed 或追加选择，继续已冻结 k37 复核；最新 196/480 无异常/非有限，唯一控制器继续运行。B6/B7 禁用，仍仅 B1/a1/a3 GPU1–7。

## 2026-10-20T04:18Z：k37 录像初稿纠错与资源复核（D028）

第二批八例初稿在全部观看和密集复核结束前过早冻结，部分描述不准确。完成全部三视角、三例密集片段后以独立 corrections.json 修正，并更新完成复核时间；原字节及原时间保留，不能把它们解释为当时已完整观看。撤回红罐稳定落点偏差、黄色杯搬运、看不到机械臂等错误描述，改按可见倾倒/掉落、连续追随绿色非任务小车及不确定停滞记录。更正链验证了原标签哈希、视频/场景身份及与源回合的一致性；不修改 success/status，后续统计必须加载全部 review 专属更正链。第一批证据补充亦已冻结。累计复核 16 例，代理评审而非独立人类盲评。

唯一复核控制器正常推进，最近 395/480 无异常/非有限。重新核验网络、SSH 路由及 a3 协调文件；历史路线已新增 a7/B8/a4 原始基线重跑，RTC 不使用这些节点。继续仅 B1/a1/a3 GPU1–7，B6/B7 禁用，GPU0 不动。

## 2026-10-20T04:45Z：用户接管效果监督与阶段审批（D029）

用户最新指令取代此前全程自动推进：后续视觉检查、门槛通过与阶段进入由用户决定。核验 UID、命令与 campaign 路径后停止本任务本地自动控制器3268264，其包装进程随后退出；不停止远端当前 episode，已派发的480回合 k37 复核可收尾并释放自建服务器。新增 campaign/USER_REVIEW_HOLD.json，并在控制器入口检测该文件直接返回；真实CLI smoke确认不触发任务派发，5项既有恢复/收集测试通过。未生成或派发全量任务。协调文件已登记用户接管与资源收尾，B6/B7继续禁用。

不再新增代理视觉标签；第3批12例保留未标注，已有标签/更正链仅作待用户复核的代理草稿。建立人工帧图入口（349个A失败、28个k37失败）及1433个已完成回合的原始视频位置表，含成功和失败，便于按同seed比较。资料不预填代理类别，不将用户接管视作对既有草稿的认可。

04:45UTC冻结快照：复核473/480全valid，7未完成，NaN/Inf与runtime_error均0，37.5699episodeGPUh；不以部分结果判clean门槛或选择k。交接报告Results/rtc/supervision-handoff-20261020列出真实RTC边界门槛未通过、跨内核筛查未通过、人工验收未完成、完整复核待收齐及全量未开始。阶段名称按设计文档统一：C=k37复核（代码review），D=全量（代码C-*），避免旧命名误导。

## 2026-10-20T05:03Z：用户指定六回合视觉对比（D030）

用户明确要求 RTC/组合基线分别跑 click_bell、click_alarmclock、place_can_basket 各1回合，保存完整录像并交付ROG Windows桌面HTML。独立manual_visual范围，共6回合，不解除主campaign的USER_REVIEW_HOLD，不自动认定RTC真实门槛通过或进入全量。

运行前固定8k、clean、k35、RTC beta10/alpha1/d0；采用先前候选k35及已测上限beta10。每任务选v1首个有效seed（bell0、alarmclock1、basket0），两方法同初始场景/hash与policy_seed0；不按既有成功/失败挑选seed。完整录像保留初始帧及每高层动作后三视角，额外保存全部推理点RGB以便诊断。零裁剪录像、成功判定和官方执行器沿用原设置。

核验B1/lyg2024旧队列完成及GPU1–6空闲、共享协调文件后，登记并在/var/tmp/chenyuhong/rtc-20261020T050304Z-demo启动；B6/B7和GPU0不使用。本地Operations/rtc/visual-demo-20261020T050250Z保存冻结任务和派发hash。ROG-Windows hostname核验CNS202640156122；桌面按交互用户注册表原始路径解析，避免SSH账户环境变量误导。新增离线HTML生成器支持并排同步播放、逐帧/速度/视角切换、用户观察记录导出；不预填视觉分类或效果判断。

## 2026-10-20：六回合完成与离线播放器验证（D031）

6/6 valid且成功，逐步非有限计数0；RTC/组合动作数为bell65/68、alarmclock61/60、basket225/228，两个条件各11次推理、110去噪步。无重跑或换seed，episode成本0.22862GPUh。B1 GPU1–6全部自然释放，原始结果不变，主campaign人工审批hold继续。

浏览器逐帧烟测发现原始fragmented MP4从PTS0.1秒开始，时间0.05秒被clamp；新增完整stream-copy remux播放副本将时间轴移到0，逐packet哈希序列与原视频相同。原视频保留，不裁剪或重编码。修复后三任务6视频的加载、同步播放、逐帧和视角切换全部通过，无脚本异常；完整视频解码和动作数+1帧覆盖验证通过。桌面交付包包含原始视频、播放副本、结果、场景、每步日志、数值摘要和用户观察入口；不写代理视觉结论。报告Results/rtc/manual-visual-20261020。

D031交付补记：ROG Windows桌面包及快捷方式已创建；目标端64文件SHA256全部通过，原始/无损副本共12MP4，总6,442,473字节。B1释放已登记协调文件。没有启动其他阶段。

## 2026-10-20T05:16Z：用户指定同表设置的RTC k35成功率评测（D032）

用户确认表中全部六任务、两种设置各20回合，共240回合；要求与原表设置一致并加入RTC列比较。本次明确授权覆盖这240个RTC闭环回合，先前真实边界门槛失败仍保留，不解释为自动过关；主campaign USER_REVIEW_HOLD不解除，不进行代理视觉复核或下一阶段派发。

冻结8k/k35/RTC beta10 alpha1 d0、H50/flow10、BF16/vision FA2、compile关闭、policy_seed0、v1每任务每设置indices0–19。全部240个任务与已有original/combined k35的480参考行逐项核对checkpoint、seed索引、case hash和manifest hash；参考导出来源SHA256全部验证。原表成功判定及官方执行器保持，展示的6个单回合不混入，新的RTC240整组独立运行。用户本次范围明确240回合，不额外自动增加240个grad_zero；因此报告明确是部署配置效果比较，已知动作专家内核差异不被归为纯引导收益。未来恢复完整RTC阶段时仍需同内核对照。

05:16:36UTC在新私有目录/var/tmp/chenyuhong/rtc-20261020T051636Z-rtc-k35派发：B1 GPU1–6为72回合、a1/a3 GPU1–7各84回合。启动前核验当前hostname、空闲、磁盘及协调记录。B1 GPU7已有历史路线任务，完全避开；B6/B7禁用，GPU0不处理。预计20–35episodeGPUh；本地Operations/rtc/rtc-success-k35-20261020T051621Z保留冻结计划及scope。

独立监控只负责数值/异常/磁盘保护、收集和报告，不负责派发下一阶段。完整240覆盖验证后，报告同时核对精度/归一化/checkpoint proofs，列出逐任务clean/randomized成功率及对原始/组合的配对CI和exact检验。6项统计/收集回归通过。视觉判断继续由用户负责。

## 2026-10-20：用户指定RTC240回合完成（D033）

06:37UTC（北京时间14:37）完成240/240，所有valid、非有限/运行异常/无效场景均0，20.29824episodeGPUh。RTC8k/k35/beta10 clean101/120=84.17%，与原始/组合均相同；randomized37/120=30.83%，原始33/120=27.50%、组合38/120=31.67%。对原始randomized差+3.33pp CI[0,7.50]、5gained/1lost、p0.21875；对组合−0.83pp CI[−5,3.33]、p1。未证实成功率改善或优于组合，不将边界数值改善直接等同任务收益。

报告Results/rtc/rtc-k35-requested-20261020T063709Z含逐任务表、配对CI/exact、720行（240新RTC+480既有参考）的CSV、完整数值审计摘要和配置。覆盖/scene与checkpoint元信息验证通过，原SHA256SUMS全部通过；解释另写interpretation.md不覆盖自动报告。原始录像不做新的代理视觉分类。

查询确认B1/a1/a3本run complete72/84/84且无活跃进程，当前B1其他占用不处理。主campaign USER_REVIEW_HOLD保持，没有下一阶段派发。用户决定后续验收及推进。

## 2026-10-20：用户结项、封装与 main 发布（D034）

用户明确认为现有结论足够，要求跳过所有后续阶段，将RTC和组合推理封装commit/push到main，默认组合；dev/rtc保留GitHub备份。这一指令替代此前继续等待阶段审批的状态，不表示追认未过真实门槛或完成用户视觉验收。选择公开默认combined/k35/8k，RTC显式启用beta10/alpha1/d0，保持最近用户240回合与原始/组合直接对照配置。sampler、归一化、成功判定与官方执行器不变，不新增GPU回合。

增加统一python -m RTC入口、显式路径模板、可嵌入ChunkClient；要求实际执行数反馈、块哈希一致、session清理、新运行目录与冻结seed哈希。服务reset缺省切为combined，历史实验显式condition不受影响。公开入口无自动下一阶段；主campaign与用户RTC240记录新增CAMPAIGN_CLOSED.json，历史hold和结果均保留，控制器入口遇关闭标记直接返回。

40项CPU回归通过，覆盖6项公共入口/客户端检查和关闭后不可派发；shell语法与模板JSON验证通过。旧真实模型/性能证据原样保留，跨内核筛查失败、真实边界11.11%低于20%硬线、缺少RTC同内核闭环归因组均写入结项报告。默认组合是交付选择，不声称已证明总体提升或抖动减少。部署仍明确依赖已验证wrapper哈希、现有checkpoint/统计与运行环境，不静默重建基线或更新环境。

只读收齐已结束k37复核480/480 valid、0运行异常/非有限、38.26239episodeGPUh；B1/a1/a3控制器均退出。组合k37 clean106/120=88.33%、randomized38/120=31.67%，原始101/120=84.17%、36/120=30.00%；配对差+4.17pp CI[-3.33,10.83],p=.332306和+1.67pp CI[-3.33,6.67],p=.753906。最终归档Results/rtc/review-k37-final-20261020，独立于字体故障旧尝试；不执行历史k37选择或后续全量。完整范围与局限见Results/rtc/final-20261020。

主工作区存在其他路线未提交修改，不能直接checkout/merge或stash它们；使用独立集成worktree从origin/main合入dev/rtc，再非force推送main，同时推送dev/rtc。用户本次已明确授权main提交/push。源码、轻量CSV/JSON报告和更正链纳入Git；权重、视频、张量、本机路径与Operations不上传。RTC资源已释放，协调文件仅追加结项信息，不触碰其他路线任务。
