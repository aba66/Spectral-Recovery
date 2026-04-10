# User Prompt 版

下面内容用于 `user` 角色，负责提供当前项目上下文、任务目标、参考资料和特别约束。

```text
下面是当前项目上下文，请你基于这些上下文开始工作：

【当前需求】
我现在已经得到了 9 通道 cube（.npy）文件，我想构建一个从单个场景的 9 通道 cube（.npy）直接恢复出该场景的单条光谱。

【已知数据处理链路】
先把 /home/xiangdejie/projects/Hyperspectral-Recovery/dataset/origin 下的所有.qs按照 /home/xiangdejie/projects/Hyperspectral-Recovery/code/preprocessing/qs_lsc_to_9ch.py 方法，转为 9 通道文件 cube(.npy)，存在/home/xiangdejie/projects/Hyperspectral-Recovery/dataset/shiwai1 和 /home/xiangdejie/projects/Hyperspectral-Recovery/dataset/tims1；
然后基于该 9 通道文件开展后续建模。

【数据补充说明】
- 模型输入： 9 通道 cube（.npy）。
- 标签是高光谱.normal文件，如/home/xiangdejie/projects/Hyperspectral-Recovery/dataset/shiwai1/label.normal；1个输入.qs对应1个9通道.npy，1个9通道.npy对应1个.normal；同一个场景文件夹下的所有.qs对应同1个.normal；所有.normal文件都是真实采集的，不是实验室合成的。
- 模型输出：场景的单条光谱，.normal文件。
- 暂时不考虑物理先验。
- 采集协议：同一文件夹下的.qs和.normal，满足同现场、同时间、同曝光、同照明，label采集设备的使用手册为/home/xiangdejie/projects/Hyperspectral-Recovery/docs/SPIC-300用户手册V2.03.pdf，使用操作是。

【当前需要你特别注意的点】
- 不要默认“9 通道 cube -> 高光谱恢复”和“9 通道 cube -> 场景单条光谱恢复”是同一个任务。
- 先分析从 9 通道观测恢复“场景单条光谱恢复”在当前数据定义下是否可识别、是否可监督。
- 先判断是否缺少真实场景单条光谱标签、系统响应矩阵、采集协议等关键信息。
- 如果当前问题定义不足以直接训练，请优先提出更合理的问题重定义与分阶段路线。

【参考文档】
/home/xiangdejie/projects/Hyperspectral-Recovery/docs/高光谱成像数学基础.md
/home/xiangdejie/projects/Hyperspectral-Recovery/docs/Li 等 - Multi-Spectral Image Color Reproduction Supplementary Document.pdf
/home/xiangdejie/projects/Hyperspectral-Recovery/docs/Li 等 - Multi-Spectral Image Color Reproduction.pdf
/home/xiangdejie/projects/Hyperspectral-Recovery/docs/SPIC-300用户手册V2.03.pdf
```
