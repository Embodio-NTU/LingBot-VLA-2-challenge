# C 共享 seed 审计

接受 RTC 发布的不可变 `shared_seeds_v1p1`：`/mnt/cyh/lingbot-shared-seeds/20261019T204150Z`。
Manifest SHA256：`146775b0a9d25f4bf153813f4587892f57bf423ef12a27824b2753c2fb078a3e`。

- 全部1282个文件通过SHA256SUMS校验；原r004首10个seed保持不变，完整v1前缀也保留。
- C六任务×两设置的索引10–29各20个，共240个场景；均无D索引0–9交集。
- 所有新C场景显式记录plan_success和check_success为true，场景hash与provenance一致；已核对screening源码和指令生成异常回退。
- clean的click_bell、click_alarmclock、move_can_pot、press_stapler与旧r001索引10–29完全相同；lift_pot和stamp_seal各19/20重叠。使用已共享冻结清单，不根据策略结果挑选或替换。
- r001只有clean设置；不存在可供核验的r001 randomized列表。报告显式记为不可用。
- RTC验收用原r004前三个seed的18条fixture，与C无交集。RTC阶段A最终清单尚待其冻结后核对；已在协调文件请求记录，未要求更改任一路线seed。

逐场景清单、指令、哈希和重叠：[audit.json](audit.json)。审计前的代码曾错误假设r001含randomized键，失败日志保留于`seed_wait_v1.log`；修复只影响重叠报告，不更改清单或有效性门槛。

RTC随后追加了PROVENANCE_CORRECTION.json及SHA256SUMS.addendum，修正provenance中把原r004哈希误标为直接父版本哈希的问题；清单及场景内容未改。新增文件哈希另行验证通过，见[补充审计](seed_addendum_audit.json)。主审计已通过实际读取父manifest核验了正确的直接父版本。

RTC A现已冻结：v1索引0–19、click_bell/lift_pot/move_can_pot/click_alarmclock/place_can_basket/hanging_mug、两设置。与本C的前四个共同任务每设置各10个seed重叠，总80个task×setting×seed；click_bell clean共享raw seeds10–19。C独有press_stapler/stamp_seal无RTC A交集；D0–9与C仍完全分离。精确映射见[RTC A交集](seed_rtc_overlap_summary.json)，未改任一路线seed。
