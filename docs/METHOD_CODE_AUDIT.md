# 2026-12-03 · 实例约束语义高斯表征的源码核验

本文基于冻结的 `configs/system/three_branch_converged_v1.json` 和已有主表对应的实验路径。以下是本轮方法表述增加的数学关系及实现来源，而非新实验。

| 论文方法 | 主要实现 | 核验内容 |
|---|---|---|
| 统一双分支架构 | `docs/68_三分支椭球开放词汇建图架构.md`, `configs/system/three_branch_converged_v1.json` | 共享 occupied/free 几何、身份关联和对象查询接口；保留经过评测的感知和跟踪适配器。 |
| 增量对象条件高斯（Eq. pool） | `src/gmmapro/representation/lineage_gmm.py:509–565,803–945`, `src/gmmapro/representation/incremental_instance_gmm.py:56–119,853–885` | 局部计数、均值和二阶矩保留观测分布；加/减统计支持身份变更，协方差包含局部协方差和组间变化，最终增加协方差下限。 |
| 实例边界引导的紧凑几何（Eq. Ward） | `src/gmmapro/representation/incremental_instance_gmm.py:244–315,675–821` | 冻结模式在对象内部最小化边界惩罚 Ward 代价，持久视觉边界通过局部定向切面检测跨越；原始非负 Ward 代价为排序停止的下界。分裂处理几何异质性。 |
| 跨视角身份与原生高斯 | `src/gmmapro/outdoor/instance_tracks.py:257–335`, `src/gmmapro/outdoor/ellipsoid_instances.py:200–435` | 因果几何跟踪与 occupied 支持关联是不同步骤；局部稀疏身份证据、共视排他、稳定 ID 和谱系迁移维持几何—对象对应。 |
| 几何到对象的稀疏读出（Eq. responsibility） | `src/gmmapro/core/gaussian_object_query.py:24–150`, `src/gmmapro/core/object_responsibility.py:75–102`, `src/gmmapro/core/readout_cache.py` | Mahalanobis 核局部支撑、共享空间索引、状态失效重建与 CSR 稀疏乘法。几何亲和权重与占据概率是不同量；无正身份关联的支持保留 unknown。 |
| 实例约束语义融合（Eq. semanticfusion/retrieval） | `src/gmmapro/semantics/ovi_object.py:26`, `src/gmmapro/backends/gmmap_instance.py:5251`, `src/gmmapro/outdoor/object_language_bank.py:104,322`, `third_party/OVI-MAP/scripts/panoptic_mapping_.py:1689` | 覆盖率驱动的视角选择、加权特征聚合、匹配的图像/文本编码器。高维语义向量在对象/区域级维护，空间关联本身低维；不复制到自由椭球或全部占据椭球。 |
| 结构和区域语义互补 | `src/gmmapro/outdoor/segmentation.py:1237,1484`, `configs/benchmark/outdoor_unified_u18_region_odds_v1.json` | 冻结室外语义结果来自结构初始化、同编码器区域分数竞争、局部词表补全；对象语义银行提供检索。 |

论文展示共同技术架构，不再把开发预设或组件目标数写成方法创新。保留真实前端差异：CropFormer/OVI TSDF 关联及 SigLIP 与 FastSAM-S/几何跟踪及 CLIP 系列编码器。两者都连接到统一的对象级语义与连续高斯空间支持；TSDF 状态仍服务于室内追踪。原生几何只有 occupied 支持允许关联身份。论文的存储复杂度针对聚合描述符的逻辑表达，最终文件中还保留所选视角特征及对象元数据。因此实验地图大小仍采用冻结文件实测值。

原始导航数学和其他公式的对应关系见 [equation_code_ledger.md](equation_code_ledger.md)。本次没有启用先前未通过门控的 W2 合并、有限观测层残差覆盖和语义扩散等扩展。
