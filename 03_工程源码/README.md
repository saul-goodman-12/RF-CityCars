# 基于 RF-DETR 的街景汽车实例分割与边界细化

**本轮仅丁浩杰负责一次 RGB42 局部细化器的训练复现。** 组长研读算法，韩家树复算指标并绘图，张雅鑫核对车对案例并准备演示。三人无需训练。本目录只含源码及说明，不含数据、权重、裁块缓存或虚拟环境。

| 任务 | 使用的入口 | 验收内容 |
| --- | --- | --- |
| 复现一次局部训练 | 原实验机上的 `citycars_refine/train_head.py`，按组内仓库 `01_实验复核/训练过程/README.md` 操作 | 复用训练和开发裁块，选 `rgb`、种子 42、24 轮、每批 32，另存为 `RGB42_Ding_repro`。对照两次开发集裁块 IoU 曲线和最佳轮次 |
| 复核 300 张整图 | 同级目录 `04_模型实验/README.md` | 只用已发布的 B42 和 RGB42 做推理和评分。整图 AP 归属这两份已发布权重 |
| 阅读方法与核对记录 | 下方代码索引和组内仓库 `01_实验复核` | 结合原始记录解释指标、消融和正反例 |

下文的 `run_course.py all` 会重新训练多个模型。本轮复现和整图评分均无需执行它。

## 先验收，再读代码

在本文所在目录打开 PowerShell。以下两行只用 Python 3.13 标准库，分别校验源码完整性和显示入口选项，不加载权重。

~~~powershell
py -3.13 -I -B -X utf8 .\verify_package.py
py -3.13 -I -B -X utf8 .\citycars_refine\run_course.py --help
~~~

没有 py 启动器时，改用本机 Python 解释器。校验通过仅表示清单内的文件完整，不能据此声称重新做过实验。根目录的 SHA256SUMS 对应此分发版，改动代码前请另存工作副本。

## 从一辆车看懂整个流程

| 想弄清的问题 | 从哪个函数看起 |
|---|---|
| 汽车标注和预训练类别怎样对应 | prepare_citycars.py、citycars_lab/models.py |
| 早期的边界加权改了什么 | citycars_lab/boundary.py 的 bands、weighted_ce |
| 如何选择、裁剪、配对与写回 | citycars_refine/roi.py 的 candidates、assign、paste |
| 哪些信息让掩膜边缘更准确 | citycars_refine/head.py 的 inputs、Refinement、objective |
| 如何选轮次、固定候选和锁定方案 | citycars_refine/train_head.py、apply.py、lock.py |
| 如何计算 AP、局部错误率和配对区间 | citycars_lab/metrics.py、geometry.py 和 citycars_refine/comparisons.py |
| 如何减少裁剪数据的传输 | citycars_tools/fast.py 的 adjust_rgb |
| 怎样区分两批 240 图、查看消融和计时 | [补充实验索引](supplement/README.md) |

**主复核使用 300 张图片。** 固定 B42 的候选、类别、检测框和分数。RGB42 在原图裁剪区域预测掩膜修正量。主指标是其中 256 张含相邻车图上所有车的边界 AP，同时检查整批 Mask AP 不下降。具体判断规则见 [实验前的设计记录](citycars_refine/design.md)。300 张图与早期 200 图没有重复文件名，但其中 164 张与早期图有相同的拍摄序列前缀。

## 运行条件，仅供工程复现

原实验机使用 Windows 11、Python 3.13 x64、RTX 3060 Laptop 6 GB、16 GB 内存、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128。完整模型流程需要支持 CUDA BF16 的显卡。其他环境未单独验证。在新建的独立工程副本中执行以下联网安装步骤。

~~~powershell
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --index-url https://download.pytorch.org/whl/cu128 -r requirements-cu128.txt
& $py -m pip install -r requirements-win.txt
& $py -m pip install --no-deps -e .
& $py -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())"
~~~

1. 从 [Cityscapes 官方下载页](https://www.cityscapes-dataset.com/downloads/) 依授权获取 leftImg8bit_trainvaltest.zip 和 gtFine_trainvaltest.zip。保留原始两个 ZIP，放在同一文件夹中。
2. 从 [RF-DETR-Seg Small 官方预训练权重](https://repo.roboflow.com/rfdetr/rf-detr-seg-s-ft.pth) 获取初始化参数，保存为 weights/rf-detr-seg-small.pt。原文件的 SHA-256 为 6de3da31b2572cac214a1c76cce4a92a13966d56390ac2b3a3de9a8dc2b2bca3，可用 Get-FileHash 核实。官方模型、微调后的 B42 和 RGB42 细化器是三份不同的权重。
3. 已有完整本地数据、权重和锁定记录的实验机上，可在原工程根目录用该工程的解释器运行单图演示。默认输入为开发图 610，输出位于 runs/citycars_1218 下的时间戳目录。直接运行入口而不传参数也会尝试推理。只有这份源码时请使用上面的校验命令。

~~~powershell
& .\.venv\Scripts\python.exe -B .\citycars_refine\run_course.py demo
~~~

## 从头重建历史主实验

**仅在确需从头重建时使用。以下流程会启动多次实际训练。** 请在独立副本中操作，不在已有实验归档目录执行。先按上节安装环境，准备官方权重和两份 ZIP，修改示例路径。

~~~powershell
$zip = '.\datasets\Cityscapes'
& .\.venv\Scripts\python.exe -B -u .\citycars_refine\run_course.py all --archives $zip
~~~

| 阶段 | 功能与条件 |
|---|---|
| check | 课设单元测试，部分需要官方参数和已安装依赖 |
| prepare | **高成本**。生成训练和开发数据，缺少 B42 时会微调 20 轮，再生成局部训练样本 |
| pilot | **高成本**。D、E 各训练 3 轮，仅用于开发集诊断 |
| train | **高成本**。Shape、RGB、Rival 三方案各用 42、73、101 三个种子，每份 24 轮 |
| confirm、verify | 按开发集结果锁定参数，再复核 300 图、核查指标与预测一致性 |
| benchmark、demo | 已有模型的推理计时和单图演示 |

all 串联上表的主流程。历史 B42 保存于 runs/citycars_1217/B42，新复现会在 runs/citycars_1218/B42 生成。早期 200 图的正式加权对照、另两批 240 图及 672 训练均不在这个命令内。复跑环境不同可能改变权重和分数，不要在看到复核结果后重新选模。

## 代码和材料来源

- [上游 RF-DETR](https://github.com/roboflow/rf-detr) 的框架和训练器在 src/rfdetr，版本快照为 1.13.0.dev0。保留 [Apache 2.0 许可证](LICENSE)、[原项目说明](README.upstream.md) 和 [引用信息](CITATION.cff)。
- 数据、车类迁移和边界加权见 prepare_citycars.py 和 citycars_lab。局部细化与验证见 citycars_refine，快速推理与附加检查见 citycars_tools。主实验锁定的源码保持原字节，历史脚本的路径适配见补充索引。
- 方法参考 [PointRend](https://openaccess.thecvf.com/content_CVPR_2020/papers/Kirillov_PointRend_Image_Segmentation_As_Rendering_CVPR_2020_paper.pdf)、[CascadePSP](https://openaccess.thecvf.com/content_CVPR_2020/papers/Cheng_CascadePSP_Toward_Class-Agnostic_and_Very_High-Resolution_Segmentation_via_Global_and_CVPR_2020_paper.pdf)、[RefineMask](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_RefineMask_Towards_High-Quality_Instance_Segmentation_With_Fine-Grained_Features_CVPR_2021_paper.pdf) 和 [Boundary IoU](https://openaccess.thecvf.com/content/CVPR2021/html/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.html)。本项目仅评本地 Cityscapes 汽车子集，不能直接横比论文分数。
- AI 辅助了代码实现、运行排查、复核及材料整理。个人贡献按各自实际执行的代码、实验记录与分析证据填写。
