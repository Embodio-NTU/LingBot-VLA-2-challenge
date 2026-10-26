# PrismLingBot 权重交付位置

`checkpoint/`预留PrismLingBot权重。最终整合权重及相应`VERIFIED.json`暂缓提供，当前目录不代表已有可用权重。

代码和结果对应V2 adapter融合405步、PrismLingBot V3从该参数初始化再训练500步（合计905步）。V3采用clean动作主监督及内部冻结策略参考分支的自蒸馏正则，分支定义见[融合实现说明](../../02_代码材料/src/fusion/README.md#训练目标与内部策略参考分支)。本轮已评测格式为训练张量safetensors、同目录`SINGLE_COMPLETE.json`；PrismLingBot的基础组件仍分别加载固定Star/Wan等冻结资产及LingBot10500 prefix。后续整合文件需核对参数和加载格式后补入；不能直接把D16250的VERIFIED.json复用到此处。

独立D16250权重位置为上一级`../checkpoint/`，其既有校验记录单独保留。详见 `02_代码材料/src/fusion/README.md`。
