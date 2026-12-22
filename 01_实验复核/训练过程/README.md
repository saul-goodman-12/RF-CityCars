# RGB42 训练复现

[原始训练日志](../records/main300/history/RGB42.jsonl) · [逐轮成绩](细化网络逐轮成绩.csv) · [35 次训练记录](训练索引.csv) · [基础模型成绩](基础模型逐轮成绩.csv)

这次复现是为了确认换一位同学按文档操作，能否得到相近的训练结果。丁浩杰在原实验机上沿用 B42 的裁块和随机种子 42，只重训一次 RGB 局部细化器。两次使用同一台机器，无法据此判断跨设备的一致性。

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

## 训练结束后怎么用结果

1. **确认训练完整。** 打开 `runs/citycars_1218/RGB42_Ding_repro/head.json`，确认 `completed` 为 `true`，`history.jsonl` 记录了第 1 至 24 轮。保留日志、配置和这次得到的 `head.pt`。
2. **画一张对比图。** 横轴用训练轮次，纵轴用 636 个开发裁块的平均 IoU（%）。将[原始逐轮表](细化网络逐轮成绩.csv)中 `RGB42.pt` 的“开发集局部IoU（%）”和本次的 `dev_iou × 100` 按轮次对齐。两条线重合时可用实线和空心点区分。
3. **写一段复现结果给韩家树。** 原训练在第 22 轮达到最高值 81.09%。列出这次的最佳轮次和最高值，计算两次最高 IoU 的差值（本次减原始，单位为百分点）。若差异明显，先核对[原配置](../records/main300/heads.json)中 `RGB42` 的数据、种子和软件版本，再比较逐轮样本顺序与翻转记录 `order_aug_sha256`。如实说明差异，和图一起放进报告“训练复现”小节。

<details>
<summary>用 Excel 画图时，可先把本次日志导出为 CSV</summary>

在上面的 PowerShell 窗口中运行以下命令，只读取训练记录。

~~~powershell
Get-Content -LiteralPath (Join-Path $run 'history.jsonl') -Encoding UTF8 |
    ForEach-Object { ConvertFrom-Json -InputObject $_ } |
    Select-Object epoch, @{Name='dev_iou_percent';Expression={100 * $_.dev_iou}} |
    Export-Csv -LiteralPath (Join-Path $run 'curve.csv') -NoTypeInformation -Encoding UTF8 -NoClobber
~~~

导出的 `curve.csv` 已将 IoU 换算为百分数。最佳轮次取平均 IoU 最高的一轮，并列时取最早一轮。

</details>

## 300 张整图另行复核

[整图评分](../../04_模型实验)用已发布的 `B42.pt` 和 `RGB42.pt`。将实测 `scores.csv` 与原记录的 Mask AP 34.00 和 41.33 逐项对照，写明用的是原权重。本次训练的 `head.pt` 单独保存，未做整图评测就没有对应的 Mask AP。种子 42 的重复训练也不计入原有三种子均值。

## 历史训练记录

索引中的日志路径从仓库根目录算起。35 次训练共 740 轮。两张逐轮成绩表只汇总主线训练，百分数列已经换算。

| 记录 | 次数 | 日志位置 |
| --- | ---: | --- |
| B42（T384）、T672 | 2 | [基础模型](../records/fresh240/history) |
| Shape、RGB、Rival，种子 42、73、101 | 9 | [主线细化器](../records/main300/history) |
| C42、D42、4 次短试、18 次补充消融 | 24 | [其他历史训练](history) |

基础检测器在开发集 100 张整图上用 Mask AP 选轮。细化器在 636 个开发裁块上用平均 IoU 选轮。B42、T672 和 RGB42 分别选第 14、18 和 22 轮。RGB73 的末轮耗时有异常跳增，原值保留。训练耗时不能当作推理延迟。

[发布附件](https://github.com/saul-goodman-12/RF-CityCars/releases/tag/v4.0)单独解压。主包 11 份权重用于 [04 模型实验](../../04_模型实验)。如需追溯附包中的另外 20 份权重，将附包内 `06_训练档案/weights` 复制到本目录的 `weights`，按索引核对摘要。4 次短试只提供日志和权重摘要。不要用旧包覆盖当前仓库。
