# 训练记录与补充训练

[35 次训练索引](训练索引.csv) · [基础模型逐轮成绩](基础模型逐轮成绩.csv) · [细化器逐轮成绩](细化网络逐轮成绩.csv) · [整图评分](../records/main300/scores.csv)

## 补充训练

这三次计划在**已配好环境和裁块的原实验机**上进行。每人负责一个输入版本，用同一个新种子 2026、相同的数据顺序、24 轮、每批 32 个裁块。比较 RGB 相对 Shape 的变化，再比较 Rival 相对 RGB 的变化。

| 操作人 | 版本 | 提供给细化器的信息 |
| --- | --- | --- |
| 丁浩杰 | Shape2026 | 粗掩膜与边界距离 |
| 韩家树 | RGB2026 | 另加原图颜色和局部色差 |
| 张雅鑫 | Rival2026 | 在 RGB 基础上再加邻车提示 |

在原实验工程根目录打开 PowerShell。先确认有 `.venv`、`data/citycars_main` 的清单和标注，以及 `runs/citycars_1218` 下的 `train_rois` 和 `dev_rois`。下面的检查只读缓存，应分别显示 3,876 和 636 个 128 × 128 裁块，CUDA 与 BF16 均可用。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -c "import torch; from citycars_refine.patches import load; from citycars_refine.plans import RUN; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported()); print(load(RUN/'train_rois','train')[0].shape, load(RUN/'dev_rois','valid')[0].shape)"
~~~

从 GitHub 下载的代码不含裁块。缺少缓存时先联系组长安排实验机。完整建库和复现流程见[工程说明](../../03_工程源码)，其中 `all` 会触发多轮训练。

### 各人只运行对应的一条训练命令

下列命令会启动真实训练并写入独立目录。同一台机器依次执行，已有同名目录时先查记录，重跑请换新名称并说明原因。

~~~powershell
# 丁浩杰
& $py -B -u -m citycars_refine.train_head shape Shape2026 --seed 2026 --epochs 24 --batch 32
# 韩家树
& $py -B -u -m citycars_refine.train_head rgb RGB2026 --seed 2026 --epochs 24 --batch 32
# 张雅鑫
& $py -B -u -m citycars_refine.train_head rival Rival2026 --seed 2026 --epochs 24 --batch 32
~~~

### 记录和绘图

1. 每人从 `runs/citycars_1218/实验名` 交 `history.jsonl` 和 `head.json`。保留实验名，模型参数留在实验机。核对 24 行日志、`completed=true`、样本数和实际设备。
2. 从 `history.jsonl` 的 `dev_iou` 找最高轮，并列取最早，与 `best_epoch` 对照。丁浩杰用轮次作横轴、`dev_iou × 100` 作纵轴绘制三条曲线。韩家树结合各人记录分析差异。
3. 每人说明输入变化、控制条件、结果及局限。只报告完成的实验。新训练只直接得到开发集裁块平均 IoU，不能套用 RGB42 的整图分数。保留新日志，和下方历史存档分开。

[训练入口](../../03_工程源码/citycars_refine/train_head.py) · [输入通道和损失](../../03_工程源码/citycars_refine/head.py) · [裁块来源](../../03_工程源码/citycars_refine/patches.py)

## 已有 35 次训练

索引中的日志路径从仓库根目录算起。740 轮日志分布在下列三个位置，每份只保存一次。两张逐轮成绩表只汇总主线训练，百分数列已经换算。

| 记录 | 次数 | 日志位置 |
| --- | ---: | --- |
| B42（T384）、T672 | 2 | [基础模型](../records/fresh240/history) |
| Shape、RGB、Rival，种子 42、73、101 | 9 | [主线细化器](../records/main300/history) |
| C42、D42、4 次短试、18 次补充消融 | 24 | [其他历史训练](history) |

基础检测器在开发集 100 张整图上用 Mask AP 选轮。细化器在 636 个开发裁块上用平均 IoU 选轮。B42、T672 和 RGB42 分别选第 14、18 和 22 轮。RGB73 的末轮耗时有异常跳增，原值保留。训练耗时不能当作推理延迟。

[发布附件](https://github.com/saul-goodman-12/RF-CityCars/releases/tag/v4.0)单独解压。主包 11 份权重用于 [04 模型实验](../../04_模型实验)。如需追溯附包中的另外 20 份权重，将附包内 `06_训练档案/weights` 复制到本目录的 `weights`，按索引核对摘要。4 次短试只提供日志和权重摘要。不要用旧包覆盖当前仓库。
