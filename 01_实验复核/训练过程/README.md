# RGB42 单人复现与历史训练记录

[四人任务指南](../../02_报告与答辩/四人分工与实验指南.docx) · [训练索引](训练索引.csv) · [基础模型逐轮成绩](基础模型逐轮成绩.csv) · [细化器逐轮成绩](细化网络逐轮成绩.csv)

**仅丁浩杰负责一次同配置训练复现。** 目标是核对 RGB42 的开发集曲线、选轮和差异。保留原始权重、日志及全部正式成绩。其他成员按[实验复核说明](../README.md)分析历史记录即可。

| 工作 | 使用的模型与数据 | 产出 |
| --- | --- | --- |
| 本轮复现 | 固定基础模型的裁块，独立训练一次 RGB 细化器。训练 3,876 块，开发 636 块 | 每轮训练损失、局部 IoU、新旧曲线、选轮对照 |
| 另做整图复核 | 已发布 B42 与 B42 加原始 RGB42，使用 main300 的 300 张整图 | 两行整图评分。历史 Mask AP 为 34.00 和 41.33，单列实际复核值 |

## 先看代码与数据

- [patches.py](../../03_工程源码/citycars_refine/patches.py) 的 `load` 校验裁块和标注。[head.py](../../03_工程源码/citycars_refine/head.py) 的 `inputs` 组合图像、局部色差、粗掩膜及边界距离，`objective` 计算边缘加权损失和 Dice 损失。
- [train_head.py](../../03_工程源码/citycars_refine/train_head.py) 的 `train` 执行训练，`proxy` 在每轮末计算 636 个开发裁块的平均 IoU。IoU 为预测与标注的交集面积除以并集面积。
- [原始 RGB42 逐轮日志](../records/main300/history/RGB42.jsonl) 的 `dev_iou` 是 0 到 1 的数值。画百分比曲线时乘 100 一次。[细化网络逐轮成绩](细化网络逐轮成绩.csv)的百分数列已经换算。

## 第一步 只读预检

以下命令在**原实验机工程根目录**的 PowerShell 中使用。确认已获数据使用权限，且有 `.venv`、`data/citycars_main` 的清单和标注、`runs/citycars_1218` 下的两个裁块缓存。GitHub 下载包不含这些本机文件。

~~~powershell
Set-Location -LiteralPath 'D:\develop\repos\rf-detr'
$py = '.\.venv\Scripts\python.exe'
$run = '.\runs\citycars_1218\RGB42_Ding_repro'
Test-Path -LiteralPath $run
& $py -B -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
& $py -B -c "from citycars_refine.patches import load; from citycars_refine.plans import RUN; print(load(RUN/'train_rois','train')[0].shape, load(RUN/'dev_rois','valid')[0].shape)"
~~~

预期新目录不存在，第一项返回 `False`。CUDA、BF16 均为 `True`，两组形状为 `(3876, 128, 128, 7)` 和 `(636, 128, 128, 7)`。若缓存校验报错或目录已存在，先核对原机文件和上次记录。不要清空已有目录或运行全流程 `run_course.py all`。

## 第二步 丁浩杰正式复现时再运行

**下面这一段会启动真实训练。** 只在安排好的实验时段由丁浩杰执行。保持上一步的 PowerShell 窗口和目录。使用 RGB 输入、种子 42、24 轮、每批 32 个裁块。只训练细化器。脚本会拒绝复用已有输出目录。

~~~powershell
& $py -B -u -m citycars_refine.train_head rgb RGB42_Ding_repro --seed 42 --epochs 24 --batch 32
~~~

## 第三步 对照和绘图

1. 在 `runs/citycars_1218/RGB42_Ding_repro` 下保留 `history.jsonl` 和 `head.json`。检查有完整的第 1 至 24 轮、`completed=true`、输入模式、种子、样本数和设备。模型参数 `head.pt` 留在实验机。
2. 独立找出本人日志中 `dev_iou` 的最高轮，并列取最早，与 `head.json` 的 `best_epoch`、`best_dev_iou` 核对。再对照原始 RGB42 的第 22 轮、81.09%。原始值只作参照，不设必须相等的验收线。
3. 按 `epoch` 对齐两份日志，画开发集平均 IoU 的原始与复现两条曲线。另存逐轮表，至少保留轮次、两次损失、两次 IoU、IoU 差值（复现减原始，百分点）。记录选中轮次的变化。
4. 若有差异，先核对样本数、`initial`、每轮 `order_aug_sha256`、设备和 PyTorch 版本。保留实际数据，区分已核实的原因和待证推测。向韩家树交日志、可编辑表格、曲线和分析，向张雅鑫交讲解用图。

## 第四步 另用已发布权重完成 300 图评分

切换到 GitHub 下载的 [04_模型实验](../../04_模型实验)，按该目录说明使用已发布的 `B42.pt` 和 `RGB42.pt`。先试 1167，再跑 main300 全集，最后用 `score.py` 评分。保留 `run.json`、`summary.csv`、`scores.csv`。核对两行都是 `main300 / full`，300 张、2,770 辆车。候选数与各项分数记录实测值。

本轮训练只直接产生裁块 IoU。整图脚本按清单校验已发布的权重，不能把复现的 `head.pt` 改名替换。边界 AP 从[存档复核](../README.md)取得。写清环境与操作说明，按 04 末尾的要求整理提交源码包。

## 已有 35 次训练

索引中的日志路径从仓库根目录算起。740 轮日志分布在下列三个位置，每份只保存一次。两张逐轮成绩表只汇总主线训练，百分数列已经换算。

| 记录 | 次数 | 日志位置 |
| --- | ---: | --- |
| B42（T384）、T672 | 2 | [基础模型](../records/fresh240/history) |
| Shape、RGB、Rival，种子 42、73、101 | 9 | [主线细化器](../records/main300/history) |
| C42、D42、4 次短试、18 次补充消融 | 24 | [其他历史训练](history) |

基础检测器在开发集 100 张整图上用 Mask AP 选轮。细化器在 636 个开发裁块上用平均 IoU 选轮。B42、T672 和 RGB42 分别选第 14、18 和 22 轮。RGB73 的末轮耗时有异常跳增，原值保留。训练耗时不能当作推理延迟。

[发布附件](https://github.com/saul-goodman-12/RF-CityCars/releases/tag/v4.0)单独解压。主包 11 份权重用于 [04 模型实验](../../04_模型实验)。如需追溯附包中的另外 20 份权重，将附包内 `06_训练档案/weights` 复制到本目录的 `weights`，按索引核对摘要。4 次短试只提供日志和权重摘要。不要用旧包覆盖当前仓库。
