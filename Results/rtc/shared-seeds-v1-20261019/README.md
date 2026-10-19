# Shared seed v1 发布

冻结目录：`/mnt/cyh/lingbot-shared-seeds/20261019T194525Z`。
`valid_seeds.json` SHA256：`cd56ca2ec4038f21d632d539043143636fb5e776fb82194f786c0a485b2e6ae3`。

共1160个case，100个task-setting列表。保持原r004全部前10个seed与case；click_bell、click_alarmclock、lift_pot、move_can_pot、place_can_basket、hanging_mug、press_stapler、stamp_seal各两种设置扩展到20，其余84项保持10。按raw seed升序筛选，沿用官方专家plan_success/check_success和原instruction fallback，不改变策略成功判定。

243个新增候选尝试：160 valid、83 invalid_env。逐条异常审计未发现CUDA/内存/导入类基础设施错误；包括54个专家未成功、25个物体不稳定、3个专家无target_pose和1个专家规划NoneType错误。后两种保留原筛选协议异常分类和原始traceback，不当作策略失败。

SHA256SUMS逐项验证，发布文件只读。来源、instruction与scene hash在provenance.json；完整筛选日志位于a3 `/var/tmp/chenyuhong/rtc-seed-v1-20261019T194525Z`。协调路径已通过a4追加登记，未更改权限。历史路线请求的六任务30 seed扩展在独立新版本运行，不覆写v1。

本清单用于探索性配对评测，不等于官方10000回合评测协议。
