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
