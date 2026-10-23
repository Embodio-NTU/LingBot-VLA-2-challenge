# 试管 pick-and-plug 真机分支

目标平台：UR5e + Sharpa hand。官方LingBot VLA 2初始化，RGB/state/action微调，暂不接触觉。

- [训练、转换和严格恢复入口](../../Training/trex_lingbot/README.md)
- [数据、模型、环境和checkpoint位置](../../Training/trex_lingbot/ASSETS.md)
- [正式首阶段训练配置](../../Training/trex_lingbot/lingbot_trex.yaml)
- [分支原生打包检查](../../Results/smoke/trex-branch-package-20261024/README.md)
- [8卡短训与完整保存恢复验证](../../Results/smoke/trex-rgb-20261024/README.md)

此分支不用于仿真比赛clean-only提交。数据下载后须先校验并完成正式转换；4000步训练尚未启动。UR5e+Sharpa实时执行桥接尚待开发，训练checkpoint不能直接替代控制器。
