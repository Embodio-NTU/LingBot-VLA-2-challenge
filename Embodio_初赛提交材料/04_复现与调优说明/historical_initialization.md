# 历史初始化资产身份（非训练阶段）

主方法只有V2融合与V3联合训练，见[训练说明](fusion500_training.md)。
原提交的projection.weight/bias来自早期实验checkpoint500，随后在V2/V3继续训练；
40个theta和160个LoRA张量没有继承。团队报告早期实现有bug、整体方案未达到预期；
未做受控消融证明其与随机初始化等价、收益为零或不可替代。

本包不包含该早期实验的训练代码、配置或重建入口。历史模式直接使用另行提供的原始投影初始化文件，
先核验下表SHA256，再检查来源run、step和张量集合；不接受用新run冒充该资产。
缺少此资产时可显式选择随机投影进行新的V2/V3训练，但不能宣称恢复原始参数轨迹。
加载最终提交checkpoint500不要求重训投影来源实验。

以下C为`../02_代码材料`；只保留审计身份，不包含权重和机器路径。

| 节点 | 原始run／版本 | 校验身份 |
| --- | --- | --- |
| 10500 prefix | 团队提供的正式step10500 | manifest SHA256 `16eed99038b4f75bb65f66f7126a9424d53c4721bc07871c6f1f18f001c1bc20`；路径无关张量身份见 `C/assets/prism_fusion/prefix10500.identity.json` |
| Star | HF `THUSI-Lab/PrismWAM-Star` robotwin revision `4bee934a2e0c3b0244afadf0821e990e738d4c78` | 依赖逐文件哈希见 `C/assets/prism_fusion.manifest.json` |
| 早期实验投影来源 | run `e75461d2d31c40319099263b3a7d6586`；源码 `cd2bc12c8a438a9db5781b8f8ed6428619e8e521` | step500 state SHA256 `797ce6f7c19a713cdced2364026c0d57eef0549d6f7773b21150086957a5280d` |
| 历史投影→V2 | 历史投影初始化文件 | SHA256 `44ff29e1ef4c6858ef4447cd768b0f9eb0d225e7cd0a73073df4bae59afa117e` |
| V2 | run `3ce2917da08e4796a0cea9ba693bdb2e`；源码 `499eda35cc059c37112e97ae9b44844d5254fa6d` | step405 manifest SHA256 `d85d13a059106de1d342d708230cfd9983a2ffaec868240bc291e5ca7a8b3a63` |
| V2→V3 | 历史初始化文件 | SHA256 `94855d6d285bda9aa740f706cd5e56428e9a7d245f0aca996b0000fe939efe1c` |
| V3 | run `27d32e535ff94e5a961cc5d0bfed3520`；初始源码 `6ded3eb1d34eadcf41d822ebccbda815c0639e25`；step25后源码 `6899210e63fc83041d450237032cae8a80b8528f` | step500 manifest SHA256 `9053b80475322f9ccb8a9651c662979e810899106f538dcdbc328c9012e98fe6` |

这些身份来自原run的base、launch、checkpoint manifest及恢复日志交叉核对，
不表示已重新读取全部大型权重验证每个最终张量。历史导出所需冻结基础bundle也是外部资产，
其容器格式保留历史来源标识；读取该容器不等于保留或执行早期训练框架。
