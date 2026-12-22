# KITTI 2015 汽车实例分割练习数据

## 署名与使用范围

街景图与原始人工标注 © [The KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/)。项目作者包括 Andreas Geiger、Philip Lenz、Christoph Stiller 和 Raquel Urtasun。语义与实例分割基准的开发工具署名 Andreas Geiger、Hassan Abu Alhaija。

原始数据与本目录中转换后的标注采用 [CC BY-NC-SA 3.0 Unported](https://creativecommons.org/licenses/by-nc-sa/3.0/)（署名、非商业性使用、相同方式共享）。只作非商业使用。转发数据和派生图像时请保留署名、来源与许可链接，并说明改动。基于原图的裁剪、缩放、预测轮廓叠加图等派生内容按相同许可分享。许可范围限于上述材料，其他项目文件按各自许可使用。[许可全文](https://creativecommons.org/licenses/by-nc-sa/3.0/legalcode)。

## 数据来源和改动

按[官方实例分割基准](https://www.cvlibs.net/datasets/kitti/eval_instance_seg.php?benchmark=instanceSeg2015)训练部分的编号顺序，取前 12 个左目帧（000000_10.png 至 000011_10.png），每张 1242 × 375 像素。未按模型表现挑选。12 张均含独立汽车，共 107 辆。其中 5 张另含汽车群体区域。图像之间可能相关，不适合据此推断总体性能。

- images 文件夹保留 [data_semantics.zip](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_semantics.zip) 的 training/image_2 下原始 PNG 字节。
- instance 文件夹保留同包 training/instance 下的原始 16 位实例标注。图像与标注逐一同名匹配。上述两类文件均核验了 ZIP 中登记的原始长度和 CRC32。
- labels 文件夹为课程工具生成的单类 16 位汽车标注。依据 [官方开发工具](https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_semantics.zip) 中 README.md、devkit/helpers/labels.py 和 devkit/helpers/kitti_to_cityscapes.py 的规则，以原始像素值除以 256 的整数商为类别，余数为实例号。仅保留类别 26 的汽车。非零实例号转为 26000 加实例号，群体区域用 26 表示，其余类别置 0。所有汽车的原始像素位置均保持不变。未使用模型生成标签。
- index.csv 记录每张图的尺寸、独立车数、面积至少 100 像素的车数、单车像素总数、群体像素数，以及三类文件的 SHA-256。面积统计仅供检查，未在标签转换时剔除小车。
- labels 已生成。可选运行 `python rebuild_labels.py`，依赖 NumPy 和 Pillow。脚本核验原文件摘要，逐像素检查转换结果，或重新生成缺失的标签，保留现有文件。

这里的评分只用于本组在 KITTI 12 张图上的小样本练习。请与 Cityscapes 各批实验分开报告，勿作为 KITTI 官方成绩或向排行榜提交。

## 引用

1. Hassan Abu Alhaija, Siva Karthik Mustikovela, Lars Mescheder, Andreas Geiger, Carsten Rother. *Augmented Reality Meets Computer Vision: Efficient Data Generation for Urban Driving Scenes*. International Journal of Computer Vision, 2018.
2. Andreas Geiger, Philip Lenz, Raquel Urtasun. *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite*. CVPR, 2012.
