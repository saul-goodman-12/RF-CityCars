# 补充核查

这些表用于核对已有结果。所有 AP 和 AP 差值均用点数，区间为按图配对重抽 1,000 次的 95% 区间。不同批次的绝对分数不能直接相减。

## 七批图片是否重复

[七批名单](七批名单.csv)合并六批原索引与历史 defense160 的选图计划、预测清单。共 1,840 行，均来自 Cityscapes 官方 train 或 val。按图号对应原记录。image_hash 取左目文件名的 SHA-256 前 24 位，sequence_hash 使用城市和序列编号。同名计数为零只能排除重复文件名。

[序列核查](序列核查.csv)每格统计行批次里有多少张图与列批次共享序列前缀，空格表示自身。例如开发集 34 张与训练图共享前缀，反向统计是 224 张。主复核 300 图中排除与训练、开发、早期 200 图共享前缀的帧，筛 keep136=1 剩 136 张。排除的 164 张恰好覆盖 Frankfurt 全部样本，属于事后核查。可在上级目录运行 `python review.py a` 核对 05_sensitivity136。

## 固定 B42 时，直接放大能否胜过细化

另 160 图（5001–5160）固定使用 384 微调的 B42。方案后缀是推理边长，B 表示直接推理，RGB 表示加 RGB42。Top3 在 384 下只尝试细化得分最高的三个候选，其余预测保留。

- [方案汇总](defense160/summary.csv)的 mask 和 box 覆盖 160 图、1,469 辆车。boundary 仅覆盖其中 130 张含相邻车的图、1,428 辆车。refined 为全批细化裁剪总数。
- [配对差](defense160/intervals.csv)按 candidate 减 reference。筛 mask、B672、RGB384，直接 672 比 384 加细化高 3.17 点。可用汇总表验算点差。区间从历史 intervals.json 换算为点，未附逐图预测和各次重抽值。
- [原始计时](defense160/timing.csv)每种方案取前 48 图，每图 6 次。筛 method 后对 288 个 ms 值取 MEDIAN 和 PERCENTILE.INC 的 0.95 分位。count 是本次裁剪数。RTX 3060 Laptop GPU 单图计时，含 CPU 处理和同步，排除读图、绘图和评分。

## 改善是否集中在靠近邻车的一侧

[同车两侧汇总](within_car.csv)按固定框一对一匹配（分数至少 0.40，框 IoU 至少 0.50），只保留两侧边界都非空的车辆。main300 为 243 图的 1,212 辆车，prior240 为 197 图的 1,148 辆车。原始 locality_new240 的图号属于前 240 图，已按图号标明。两批分开统计，每辆车等权。

near 为邻车侧，other 为其余侧。gain 是 B 错误率减 RGB42 错误率。excess 等于 near_gain 减 other_gain。主复核的两侧分别降低 6.27 和 7.74 个百分点，邻车侧降幅较小。该统计与 [719 对共同匹配车对](../records/main300/pairs.csv) 的单位和筛选条件不同。

## 原包已有的配对表

- [前 240 图](../records/prior240/ablation_paired.csv)筛 left=RGB42、right=Low42。difference 为左减右。mask 用 240 图，boundary 用 202 图。
- [新 240 图](../records/fresh240/fresh_paired.csv)筛 comparison=refiner_vs_864_new。固定 672 微调，delta 为 672 加细化减直接 864。mask 用 240 图，boundary 用 198 图。两项区间均跨零，不能据此断定哪条路线更准。
