# 模型输入扰动 CPU 验证

2026-10-21，在 RBS-PC（`CNS202640156102`）使用已有 AntiDataGen 环境，Python 3.11 / PyTorch 2.7.0+cu128，以 CPU 执行；未启动远端训练或修改运行中的实验。

```bash
eval "$(~/miniconda3/bin/conda shell.bash hook)"
conda activate AntiDataGen
PYTHONPATH="$PWD/Training:$PWD" python -m unittest \
  Training.input_perturbation.test_input_perturbation \
  Augmentation.V6.test_v6 -v
```

结果：**21/21 通过**，其中新增模型扰动 16 项、既有 V6 回归 5 项。

- 状态：高斯 std、整体丢弃概率、可学习空向量梯度、夹爪小噪声、填充与原输入不变。
- 视觉：每样本比例与每相机随机掩码、缺失视角不变、主嵌入和 DeepStack 同步遮挡、掩码向量梯度。
- 特征噪声：相对范数标定、零特征、BF16 dtype 与有限数值。
- 推理及复现：eval/关闭配置精确恒等且不消耗 RNG；保存/加载参数与 RNG 重放。
- 编译：`torch.compile(backend='aot_eager', fullgraph=True)` 前向与反向。
- 接入：临时目录完整 prepare；实际安装后的 `embed_prefix` 方法在轻量视觉 stub 上运行，检查 position IDs、attention/padding/visual mask、序列长度、语言和特殊 token 不变。
- checkpoint：真实单进程 DCP IO；旧模型与 AdamW 动量保留、新参数 step/moment 为零、训练后新 DCP 严格保存/恢复；额外覆盖仓库 Muon + AdamW 组合、完整迁移入口的元数据检查、其他权重/动量缺失和参数组错序拒绝。

测试发现并修正了 ParameterList 的 compile 迭代兼容问题、DCP 优化器初始化 dummy step 导致新增参数 step=1 的问题，以及 CLI 将 `data.joints` 解析为字符串列表的差异。

限制：不是完整 6B 模型或真实 Qwen mRoPE 内核测试；位置不变检查使用实际 prefix 构造方法与 stub 位置生成器。未验证 PyTorch 2.8、CUDA/Inductor、8 卡 FSDP2 分片续训、GPU 内存/吞吐和实际策略效果。模型扰动实现与验证不代表比赛方确认合规。
