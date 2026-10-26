# 融合权重交付位置

`checkpoint/`预留LingBot + PrismWAM-Star融合权重。最终整合权重及相应`VERIFIED.json`暂缓提供，当前目录不代表已有可用权重。

代码和结果对应V2 step405初始化、V3再训练500步（合计905步）的参数。本轮已评测格式为训练张量safetensors、同目录`SINGLE_COMPLETE.json`，外接固定Star/Wan等冻结资产及LingBot10500 prefix。后续整合文件需核对参数和加载格式后补入；不能直接把D16250的VERIFIED.json复用到此处。

独立D16250权重位置为上一级`../checkpoint/`，其既有校验记录单独保留。详见 `02_代码材料/src/fusion/README.md`。
