# RGB42 训练复现

[原始训练日志](../records/main300/history/RGB42.jsonl) · [逐轮成绩](细化网络逐轮成绩.csv) · [35 次训练记录](训练索引.csv) · [基础模型成绩](基础模型逐轮成绩.csv)

丁浩杰按原来的设置训练一次 RGB 局部细化网络，比较两次训练的曲线和最佳轮次。基础模型沿用原来的 B42。

训练时看的是 636 个开发裁块的平均 IoU。另一个实验用已发布的权重计算 [300 张整图的 Mask AP](../../04_模型实验)。两项结果分开记录。

## 代码和数据

- [patches.py](../../03_工程源码/citycars_refine/patches.py) 的 `load` 校验裁块和标注。[head.py](../../03_工程源码/citycars_refine/head.py) 的 `inputs` 组合图像、局部色差、粗掩膜及边界距离，`objective` 计算边缘加权损失和 Dice 损失。
- [train_head.py](../../03_工程源码/citycars_refine/train_head.py) 的 `train` 执行训练，`proxy` 在每轮末计算 636 个开发裁块的平均 IoU。IoU 为预测与标注的交集面积除以并集面积。
- [原始 RGB42 逐轮日志](../records/main300/history/RGB42.jsonl) 的 `dev_iou` 是 0 到 1 的数值。画百分比曲线时乘 100 一次。[细化网络逐轮成绩](细化网络逐轮成绩.csv)的百分数列已经换算。

## 检查训练环境

在原实验机上打开 PowerShell。下面的命令只检查环境和缓存，不会启动训练。原工程需要保留 `.venv`、`data/citycars_main` 的清单和标注，以及 `runs/citycars_1218` 下的两个裁块缓存。

~~~powershell
Set-Location -LiteralPath 'D:\develop\repos\rf-detr'
$py = '.\.venv\Scripts\python.exe'
$run = '.\runs\citycars_1218\RGB42_Ding_repro'
Test-Path -LiteralPath $run
& $py -B -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
& $py -B -c "from citycars_refine.patches import load; from citycars_refine.plans import RUN; print(load(RUN/'train_rois','train')[0].shape, load(RUN/'dev_rois','valid')[0].shape)"
~~~

首次运行时，新目录还不存在，第一项应返回 `False`。CUDA、BF16 均为 `True`，两组形状为 `(3876, 128, 128, 7)` 和 `(636, 128, 128, 7)`。若缓存校验报错或目录已存在，先核对原机文件和上次记录。不要清空已有目录或运行全流程 `run_course.py all`。

## 复现训练

**下面的命令会启动训练。** 在通过上面检查的 PowerShell 窗口中执行。新结果保存在独立目录，已有同名目录时脚本会停止。

~~~powershell
& $py -B -u -m citycars_refine.train_head rgb RGB42_Ding_repro --seed 42 --epochs 24 --batch 32
~~~

## 比较两次训练的结果

在 `runs/citycars_1218/RGB42_Ding_repro` 中查看 `history.jsonl` 和 `head.json`。把两次训练的开发集 IoU 按轮次画在同一张图上。IoU 最高的一轮为最佳轮次，并列时取最早一轮。原始记录的最佳值是第 22 轮的 81.09%。

如有差异，可以从训练数据、随机种子、样本顺序和运行环境入手分析。保留本次实际结果。整图评分脚本会校验已发布的权重，不能用本次训练得到的 `head.pt` 替换它们。

## 历史训练记录

索引中的日志路径从仓库根目录算起。35 次训练共 740 轮。两张逐轮成绩表只汇总主线训练，百分数列已经换算。

| 记录 | 次数 | 日志位置 |
| --- | ---: | --- |
| B42（T384）、T672 | 2 | [基础模型](../records/fresh240/history) |
| Shape、RGB、Rival，种子 42、73、101 | 9 | [主线细化器](../records/main300/history) |
| C42、D42、4 次短试、18 次补充消融 | 24 | [其他历史训练](history) |

基础检测器在开发集 100 张整图上用 Mask AP 选轮。细化器在 636 个开发裁块上用平均 IoU 选轮。B42、T672 和 RGB42 分别选第 14、18 和 22 轮。RGB73 的末轮耗时有异常跳增，原值保留。训练耗时不能当作推理延迟。

[发布附件](https://github.com/saul-goodman-12/RF-CityCars/releases/tag/v4.0)单独解压。主包 11 份权重用于 [04 模型实验](../../04_模型实验)。如需追溯附包中的另外 20 份权重，将附包内 `06_训练档案/weights` 复制到本目录的 `weights`，按索引核对摘要。4 次短试只提供日志和权重摘要。不要用旧包覆盖当前仓库。
