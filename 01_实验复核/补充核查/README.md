# 补充实验档案

这里保存早期诊断、160 图对照、局部反例和前 240 图补充分析。只有表格、历史源码和核查工具，未附照片、标注掩膜、模型权重或逐图预测缓存。原始训练历史在上一级，主结果和新 240 图在项目根目录的 `01_实验复核/records`。

## 五分钟核查

在本目录用 Python 3.10 或更高版本运行下面的命令。核查程序只使用标准库，不导入历史代码，不启动模型，不修改数据。

~~~powershell
python -B check.py
~~~

程序检查文件摘要、采样计数、每次计时、若干同图差值、同车两侧的平均差，以及前 240 图 1,000 次已存重抽的区间。输出 OK 表明这些表格相互吻合。原图和预测缓存不在这里，无法据此独立重算所有 AP。源文件、原始摘要及归档时的筛选见 manifest.csv。原始路径均相对于工程 runs 或历史工作目录 history。

## 先选对批次

| 目录 | 对象 | 先看什么 |
|---|---|---|
| dev100 | 100 张开发图，871 个单车实例 | class_initialization.json 只改类别映射，resampling_dev.csv 对同一标注做两次缩放。pilot 记录另一组 D、E 三轮短试。 |
| early200 | 200 图，171 张含相邻车 | 尺寸对照.md 和 pairs.json 用正式训练的 B、C、D。D 与开发短试的 D 权重不同。 |
| main300 | 300 图，256 张含相邻车 | pair_examples.csv 看图 1167 和 1116。candidate_assignment.json 的宽松配对只用于诊断，matching_rules.json 比较不同筛选方式。 |
| extra160 | 5001–5160，1,469 辆车 | summary.csv 是六组方法，all_AP.csv 包含门槛和计数，intervals.json 是成对差值，timing.csv 是 48 × 6 × 6 次计时。 |
| prior240 | 7001–7240，2,265 辆车 | deploy 看时延，analysis 看消融与目标提示，regions 看局部错误，transfer 看迁移。resolution 单列此前这批图的分辨率补看结果。 |

历史 lab_review 源码里有个容易误解的命名。new240 指前 240 张 7001–7240，old300 指主复核。后来的 fresh240 才是 9001–9240。两批 240 图要独立列报。所有表格给出的时延是历史测量，无法承诺在别的机器上得到同样的毫秒数。

## 对照怎样解释

1. **早期诊断。** 类别迁移比较只在零次更新时检查。D、E 短试的 AP 在 pilot/scores.csv，整图配对区间重抽 500 次。coverage_E.csv 的 zero_before 和 zero_after 都来自 E 内部。三轮含辅助输出的可采样但未覆盖次数从 17,479 变为 0。这个计数不代表车辆数，也不能用它推断最终 AP 必然上升。
2. **速度。** dev100/speed/timing.csv 是早期双方法试跑，timing_compact.csv 是另一轮三方法同场测试，两轮都用开发前 50 张各 3 次。比较原实现与 compact 只用后一张表，汇总沿用 01 的 dev100/timing50.json。grid 是开发分辨率扫描，classes 是后加的三类摸底。它们不属于 300 图主评分。
3. **160 图。** 统一使用 384 训练的 B42。RGB384 和 RGB672 额外复用 RGB42。Top3 先选最高分三个候选再过尺寸门槛，保留其余预测。整体 Mask AP 用 160 图，边界 AP 取含相邻车的 130 图。直接 672 比 384 加细化的 Mask AP 高 3.17 点。计时前 48 图每图重复 6 次，先对每个方法的 288 次观测计算中位数和 P95。check.py 另以逐图中位数比较两法，回答哪一种在更多图上更快。
4. **前 240 图部署。** deploy/timing.csv 只含前 32 图，各 8 次，cost_followup.csv 是另外 208 图，各 4 次。组成和方法不同，不拼成同一个时延分布。B 指基础模型，RGB 指标准细化，Gate 提高细化门槛，Guided 为灰度引导滤波。conv_work.json 每个 128 平方局部的卷积乘加量未计裁剪和传输。network_size.json 的 B42 参数总量包含冻结部分。
5. **同车两侧与选择偏差。** regions/sectors.csv 在 384 网格按固定框匹配，sectors_native.csv 则按原图定义，两个样本集合略有不同。near_gain 是靠近另一辆车一侧的降错率，other_gain 是其余部分的降错率。差值 excess 为前者减后者。300 图的 384 网格汇总在 01 的 main300/fixed_box.json。原图口径下前 240 图的差值区间跨 0，不能证明相邻侧有额外收益。main300/example_counts.json 根据已知变化幅度选例，只作说明。pair_examples.csv 每个位置有两个二值判断。
6. **部署与消融的关系。** 前 240 图多组消融是用冻结候选重放。analysis/ablations_audit.csv 中 22,096 个候选的 RGB42 结果均与 RGB384 部署实现相符。transfer 是原多类 COCO 模型的探索，不能用来替代单类评分。batch_precision.json 只检验挑出的 12 张受影响图片，无法估计全体误差率。

**单位。** extra160 的 summary.csv、all_AP.csv 及 prior240 分数表用 0 到 100 的 AP 点。extra160/intervals.json、dev100/pilot/pilot_eval.json 的 AP 与差值是 0 到 1，转成点要乘 100。regions 的逐车原始表是比例，汇总 mean_pct 已乘 100。配对重抽按整张图进行，估计给定权重下的样本波动。事后分组没有做多重校正。

## 历史代码的适用范围

source 文件夹供阅读和检查实验设计。与 03_工程源码 内已有模块配套，未重复收录其 supplement/original 中的脚本。少数文件仅把本机绝对路径改成相对示例，保留原始行号。原始试验计划中的源码校验值对应当时的文件，变更过默认路径的归档副本另有独立摘要。历史脚本依赖原项目、归档数据、原权重或中间缓存，有的会运行推理并生成文件，不能把它们当成此次复核的入口。

| 源码 | 对照资料 |
|---|---|
| defense_run.py、defense_score.py | 160 图的组别锁定、轮换测速与匹配评分。先读取已建的计划和缓存再评分。 |
| defense_candidate.py、defense_pairs.py | 主复核的诊断配对与门槛敏感性。 |
| resolution_grid.py、three_class_check.py、check_intermediate.py、check_three_weights.py | 开发集分辨率扫描、三类检查和复核。 |
| sizeaudit/paired_sizes.py、cost_audit.py | 早期尺寸分析和参数量、耗时核查。 |
| lab_review/native_zones.py、border.py、ceiling.py、examples.py、coverage.py | 原图边界、图边距离、裁剪理论上限、样例和局部候选覆盖。 |
| lab_review 下的其余文件 | 多类保护、数值精度、权重加载和局部测试。它们引用的 experiment、dataset、deploy、locality 等模块在 03_工程源码/supplement/original/lab_review。 |

**实现取证。** 160 图的 defense_run.py 从 citycars_tools.speed 引用 adjust_rgb，实际函数来自 citycars_tools.fast。前 240 图的 deploy.py 和后续 cost_followup.py 经 application 调用它。新 240 图的 infer.py 和 measure.py 也调用同一函数。fast.py 内部使用 compact 提取局部，复核的是原 RGB42 方案。开发集 speed.py 单列的 RGB_reference 则是早期实现。即使路径相同，图片组别、测量轮次及设备驻留条件仍应分别说明。
