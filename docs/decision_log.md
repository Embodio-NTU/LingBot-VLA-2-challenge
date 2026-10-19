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
