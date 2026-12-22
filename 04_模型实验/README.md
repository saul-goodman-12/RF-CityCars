# Cityscapes 整图推理与评分

分工所需的统计、绘图和答辩材料都可离线使用，无需重新训练或推理。打包直接看[整理源码](#整理源码)。

## 本机查看四个案例

手头已有授权的 Cityscapes 原包时，可在本目录打开 PowerShell，用下面的命令只提取四张图。替换为自己的原包目录。仅使用 Python 标准库，不需要显卡或模型权重。

~~~powershell
py -3.13 -B prepare_data.py --source "D:\datasets\Cityscapes" --out .\local_data\cases --ids 1167 1084 1143 1116 --images-only
~~~

打开组内的 `02_报告与答辩/现场演示.html`，点“选择本机底图”，选择 `local_data/cases/main300/images` 中对应的 PNG。浏览器只在本机读取图片。没有底图也能比较预测。原图、标注和带照片的截图留在本机，参见 [Cityscapes 使用条款](https://www.cityscapes-dataset.com/license/)。

## 按需复跑整图评分

用已发布的 B42 和 RGB42 在同一批 300 张图上比较细化前后的分割效果。先试一张，确认环境能正常运行后再评整批。以下步骤只做推理和评分。

## 准备

- 解压项目，保持 `03_工程源码` 和 `04_模型实验` 同级。在 **04_模型实验** 里打开 PowerShell。
- 需要复跑时，组员可向组长索取 `B42.pt` 和 `RGB42.pt`，放入本目录的 `weights` 文件夹。课程核验时由本组提供权重。程序会核对[权重摘要](weights/SHA256SUMS)。GitHub 源码 ZIP 不含权重。
- 已有原包时直接使用。需要自行下载时，在 [Cityscapes 官网](https://www.cityscapes-dataset.com/register/)注册账号，按[使用条款](https://www.cityscapes-dataset.com/license/)从[官方下载页](https://www.cityscapes-dataset.com/downloads/)取得 `leftImg8bit_trainvaltest.zip` 和 `gtFine_trainvaltest.zip`，放到同一目录。两份原包可直接读取，也支持解压后的 `leftImg8bit` 和 `gtFine` 目录。保留原始 PNG 和文件名。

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

`score.py` 不计算边界 AP 和置信区间。相关统计见组内仓库 `01_实验复核/README.md`。

## 整理源码

从未放入数据和权重的副本打包。保留 [03 工程源码](../03_工程源码)、本目录的三个脚本、依赖表、数据索引、权重摘要和运行说明。按报告实际引用补充绘图或复核代码及其依赖。用干净目录解压检查，排除数据、权重、虚拟环境、运行结果和缓存。
