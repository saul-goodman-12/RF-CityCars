# RGB42 训练复现

[原始训练日志](../records/main300/history/RGB42.jsonl) · [逐轮成绩](细化网络逐轮成绩.csv) · [35 次训练记录](训练索引.csv) · [基础模型成绩](基础模型逐轮成绩.csv)

这次复现是为了确认换一位同学按文档操作，能否得到相近的训练结果。丁浩杰在原实验机上沿用 B42 的裁块和随机种子 42，只重训一次 RGB 局部细化器。两次使用同一台机器，无法据此判断跨设备的一致性。

## 代码和数据

- [patches.py](../../03_工程源码/citycars_refine/patches.py) 的 `load` 校验裁块和标注。[head.py](../../03_工程源码/citycars_refine/head.py) 的 `inputs` 组合图像、局部色差、粗掩膜及边界距离，`objective` 计算边缘加权损失和 Dice 损失。
- [train_head.py](../../03_工程源码/citycars_refine/train_head.py) 的 `train` 执行训练，`proxy` 在每轮末计算 636 个开发裁块的平均 IoU。IoU 为预测与标注的交集面积除以并集面积。
- [原始 RGB42 逐轮日志](../records/main300/history/RGB42.jsonl) 的 `dev_iou` 是 0 到 1 的数值。画百分比曲线时乘 100 一次。[细化网络逐轮成绩](细化网络逐轮成绩.csv)的百分数列已经换算。

## 检查训练环境

在原实验机上打开 PowerShell。下面的命令只检查环境和缓存，不会启动训练。原工程需要保留 `.venv`、`data/citycars_main` 的清单和标注，以及 `runs/citycars_1218` 下的两个裁块缓存。训练后对照还要用到该目录内的 `RGB42` 原记录和 `lock.json`。

~~~powershell
Set-Location -LiteralPath 'D:\develop\repos\rf-detr'
$py = '.\.venv\Scripts\python.exe'
$run = '.\runs\citycars_1218\RGB42_Ding_repro'
Test-Path -LiteralPath $run
& $py -B -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported(including_emulation=False))"
& $py -B -c "from citycars_refine.patches import load; from citycars_refine.plans import RUN; print(load(RUN/'train_rois','train')[0].shape, load(RUN/'dev_rois','valid')[0].shape)"
~~~

首次运行时，新目录还不存在，第一项应返回 `False`。CUDA、BF16 均为 `True`，两组形状为 `(3876, 128, 128, 7)` 和 `(636, 128, 128, 7)`。若缓存校验报错或目录已存在，先核对原机文件和上次记录。不要清空已有目录或运行全流程 `run_course.py all`。

## 复现训练

**下面的命令会启动训练。** 在通过上面检查的 PowerShell 窗口中执行。新结果保存在独立目录，已有同名目录时脚本会停止。

~~~powershell
& $py -B -u -m citycars_refine.train_head rgb RGB42_Ding_repro --seed 42 --epochs 24 --batch 32
~~~

## 训练后怎么判断结果是否一致

把新目录中的 `history.jsonl`、`head.json` 和 `head.pt` 保存在原机。用同一批 636 个开发裁块，比较两次训练的逐轮平均 IoU、最佳轮次和实际选中的网络参数。原来第 22 轮最高，为 **81.09%**。同分时选最早一轮。

在原工程根目录的同一 PowerShell 窗口运行下面的核对命令。它只读两份训练记录和权重，在 CPU 上比较参数，不训练也不跑模型。

~~~powershell
@'
import json
from citycars_refine.plans import RUN, read
from citycars_refine.sweep import audit_fit
from citycars_refine.train_head import load_head, state_hash

original, repeat = RUN / "RGB42", RUN / "RGB42_Ding_repro"
if original.samefile(repeat):
    raise ValueError("Two distinct runs are required")
def inspect(path):
    recipe = audit_fit(path, 42, "rgb")
    net, meta = load_head(path, "cpu")
    scores = [json.loads(line)["dev_iou"] for line in
              (path / "history.jsonl").read_text(encoding="utf8").splitlines()]
    if max(scores) != meta["best_dev_iou"]:
        raise ValueError("Best IoU differs from the log")
    print(path.name, "best_epoch", meta["best_epoch"], "best_percent", 100 * max(scores))
    return recipe, scores, state_hash(net)
if read(original / "head.json")["best_sha256"] != read(RUN / "lock.json")["weights"]["RGB42"]:
    raise ValueError("Original checkpoint changed")
a, x, u = inspect(original)
b, y, v = inspect(repeat)
print("different_settings", [k for k in a if a[k] != b[k]])
print("peak_delta_pp", 100 * (max(y) - max(x)))
print("largest_epoch_gap_pp", 100 * max(abs(i-j) for i, j in zip(x, y, strict=True)))
print("same_parameters", u == v)
'@ | & $py -B -
~~~

- `different_settings` 为空列表时，已核对的配置、数据、初始参数和样本顺序等一致。有差异时，先看两份 `head.json` 和日志，说明哪些条件变了。
- `peak_delta_pp` 是本次最高 IoU 减去原最高 IoU。`largest_epoch_gap_pp` 是逐轮比较中最大的绝对差，单位都是百分点。`same_parameters` 比较最佳模型各参数的内容。两次成绩四舍五入后相同，参数仍可能不同。
- 丁浩杰保留对照记录，向韩家树说明实测差异。逐轮结果一致时，一句话写明即可。有差异时可用 `epoch` 和 `100 × dev_iou` 画对比曲线。不要为了让结果相同而反复重训或改选轮次。

## 这次结果用在哪里

在[报告底稿](../../02_报告与答辩/报告底稿.html)第 3 页图 2 下补充同机复现结果。原三种子均值和原整图成绩保持不变。重复训练使用同一个种子，未评测的新权重没有整图 Mask AP 成绩。

只有需要检查已发布权重或推理环境时，才按[整图说明](../../04_模型实验)复跑。该流程核对的是原 B42 和 RGB42 的 Mask AP 34.00 和 41.33，不能代替对本次训练的核查。保留原文件，勿把新 `head.pt` 覆盖到发布目录。

## 历史训练记录

索引中的日志路径从仓库根目录算起。35 次训练共 740 轮。两张逐轮成绩表只汇总主线训练，百分数列已经换算。

| 记录 | 次数 | 日志位置 |
| --- | ---: | --- |
| B42（T384）、T672 | 2 | [基础模型](../records/fresh240/history) |
| Shape、RGB、Rival，种子 42、73、101 | 9 | [主线细化器](../records/main300/history) |
| C42、D42、4 次短试、18 次补充消融 | 24 | [其他历史训练](history) |

基础检测器在开发集 100 张整图上用 Mask AP 选轮。细化器在 636 个开发裁块上用平均 IoU 选轮。B42、T672 和 RGB42 分别选第 14、18 和 22 轮。RGB73 的末轮耗时有异常跳增，原值保留。训练耗时不能当作推理延迟。

[发布附件](https://github.com/saul-goodman-12/RF-CityCars/releases/tag/v4.0)单独解压。主包 11 份权重用于 [04 模型实验](../../04_模型实验)。如需追溯附包中的另外 20 份权重，将附包内 `06_训练档案/weights` 复制到本目录的 `weights`，按索引核对摘要。4 次短试只提供日志和权重摘要。不要用旧包覆盖当前仓库。
