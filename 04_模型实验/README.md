# Cityscapes 整图推理与评分

**丁浩杰负责这一项整图复核。** 用已发布的 B42 和 RGB42 在相同的 300 张图上比较细化前后效果。先试一张确认环境正常，再跑整批。此流程只做推理和评分，可独立于训练复现进行。

本轮只有丁浩杰另做一次 RGB42 局部训练复现，步骤见组内仓库 `01_实验复核/训练过程/README.md`。新目录 `RGB42_Ding_repro` 记录开发集裁块 IoU。本目录的 `predict.py` 校验发布权重，不能将新权重改名替换，也不能将本次整图 AP 记作新权重的成绩。

## 准备

- 解压项目，保持 `03_工程源码` 和 `04_模型实验` 同级。在 **04_模型实验** 里打开 PowerShell。
- 单独解压 [v4.0 主包](https://github.com/saul-goodman-12/RF-CityCars/releases/download/v4.0/RF-CityCars-team-v4.zip)，仅复制其中 `04_模型实验/weights/B42.pt` 和 `RGB42.pt` 到本目录的 `weights`。程序会核对[权重摘要](weights/SHA256SUMS)。GitHub 源码 ZIP 不含权重。
- 按 [Cityscapes 官方说明](https://www.cityscapes-dataset.com/downloads/)取得 `leftImg8bit_trainvaltest.zip` 和 `gtFine_trainvaltest.zip`，放到同一目录。两份原包可直接读取，也支持解压后的 `leftImg8bit` 和 `gtFine` 目录。保留原始 PNG 和文件名。

## 1. 配置一次环境

示例使用 Windows x64、Python 3.13。已有可用环境可跳过安装，只设置 `$py`。新建环境先执行以下命令。

~~~powershell
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
~~~

按设备选择**一条**安装 PyTorch 的命令。

~~~powershell
# NVIDIA 显卡且驱动支持 CUDA 12.8
& $py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
# 或使用 CPU
& $py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
~~~

然后安装其余依赖。后续若重新打开 PowerShell，需重新设置 `$py`。

~~~powershell
& $py -m pip install -r requirements.txt
~~~

## 2. 提取指定的 300 张图和实例标注

将示例路径换成两份 ZIP 所在目录。按[固定名单](cityscapes_index.csv)提取 main300 的 901–1200 号图片，不需要重新划分数据。

~~~powershell
& $py -B prepare_data.py --source "D:\datasets\Cityscapes" --batch main300
~~~

确认输出为 300 张，文件分别在 `local_data/main300/images` 和 `labels` 下。仅提取原图无法评分。不要把其他批次或自行缩放后的图片放进这个目录。

## 3. 单图试跑，再跑整批

~~~powershell
& $py -B predict.py --input .\local_data\main300\images\1167.png --model 384 --size 384 --head RGB42
~~~

打开输出目录中的 `0001/compare.jpg` 检查并排图，白线为人工标注。确认后对整个目录运行下方命令，一次生成 baseline 和 refined 两组结果。

~~~powershell
& $py -B predict.py --input .\local_data\main300\images --model 384 --size 384 --head RGB42
~~~

`--model` 选训练边长对应的检测器，`--size` 选推理边长。默认自动选择设备，可加 `--device cpu`。显示门槛只影响绘图。默认每种方案计时一次，不宜用它作稳定测速结论。

## 4. 复核本次分数

每次推理都在 `my_runs` 下新建目录。把下面的示例换成**整批推理**最后打印的路径。

~~~powershell
& $py -B score.py --run ".\my_runs\本次时间戳"
~~~

| 保留文件 | 怎样检查 |
| --- | --- |
| `run.json` | 检查模型、权重、推理边长、设备、精度和图片数 |
| `summary.csv` | 300 张 × 2 个方案。按 file 找 1167.png 和 1116.png，由 image 找四位编号子目录里的 compare.jpg |
| `scores.csv` | 两行均检查 main300、full、300 张、2,770 辆车。比较 Mask AP、AP50、AP75、Box AP 和候选数 |
| 各图 `predictions.json` | 留在本机供评分复核，保留原目录结构 |

将实测 `scores.csv` 与组内仓库 `01_实验复核/records/main300/scores.csv` 中的 `B`、`RGB42` 对照。整图取 `scope=all` 且 `kind=mask` 或 `box`，历史 Mask AP 为 34.00 和 41.33，Box AP 均为 45.71。若本次结果为 `subset`，写清图号和数量，仅在同一子集内比较。记录设备、数值精度及差异。

`score.py` 不计算边界 AP 和置信区间。相关统计见组内仓库 `01_实验复核/README.md`。将运行配置、评分表和差异说明交给韩家树，供张雅鑫参考的案例图须注明图号与权重来源。

## 整理源码

保留 [03 工程源码](../03_工程源码)、本目录的三个脚本、依赖表、数据索引、权重摘要和运行说明。按报告实际引用补充绘图或复核代码及其依赖。用干净目录解压检查，排除数据、权重、虚拟环境、运行结果和缓存。
