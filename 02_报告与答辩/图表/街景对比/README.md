# 街景汽车分割对比

左图为基础模型 B42，右图为 B42 加入 RGB42。两图中同一个候选沿用相同颜色。下载项目后打开 [现场演示](../../现场演示.html)，选择街景，拖动分界线查看细节。

这些照片用于展示模型输出，没有人工标注，不参与 Cityscapes 评分。五组均用 384 × 384 输入，显示置信度不低于 0.40 的汽车候选。每组两张图的取景范围完全一致。

## 1　两车交界

看左侧轿车的前轮，再沿两辆车的交界处比较轮廓。

| 基础模型 | 加入局部细化 |
| --- | --- |
| ![两车交界 · 基础模型](../街景示例_B42.jpg) | ![两车交界 · 加入细化](../街景示例_RGB42.jpg) |

照片来自 [Parked cars on street](https://commons.wikimedia.org/wiki/File:Parked_cars_on_street.jpg) · Public Domain Images · 公有领域。

## 2　路边停车

看中间深色轿车的后视镜和车轮，再看它和右侧红车相接的地方。

| 基础模型 | 加入局部细化 |
| --- | --- |
| ![路边停车 · 基础模型](02_路边停车_B42.jpg) | ![路边停车 · 加入细化](02_路边停车_RGB42.jpg) |

照片来自 [Parallel parking -- 5-28-2009](https://commons.wikimedia.org/wiki/File:Parallel_parking_--_5-28-2009.jpg) · IFCAR · 公有领域。

## 3　纽约街口

对比前排出租车的车顶灯和车轮，再观察右侧蓝色轿车的下沿。

| 基础模型 | 加入局部细化 |
| --- | --- |
| ![纽约街口 · 基础模型](03_纽约街口_B42.jpg) | ![纽约街口 · 加入细化](03_纽约街口_RGB42.jpg) |

照片来自 [E60 Street, 5th Avenue](https://commons.wikimedia.org/wiki/File:E60_Street,_5th_Avenue.jpg) · MartinThoma · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。

## 4　雨天车流

看中间橙色车辆的车轮下沿，以及左侧近处蓝色车辆的后视镜。

| 基础模型 | 加入局部细化 |
| --- | --- |
| ![雨天车流 · 基础模型](04_雨天车流_B42.jpg) | ![雨天车流 · 加入细化](04_雨天车流_RGB42.jpg) |

照片来自 [Driving Cars in a Traffic Jam](https://commons.wikimedia.org/wiki/File:Driving_Cars_in_a_Traffic_Jam.jpg) · epSos.de · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)。

## 5　台北远景

沿车道由近往远看。部分远处的车辆在两次预测中都没有显示轮廓，细化只能调整已有的候选。

| 基础模型 | 加入局部细化 |
| --- | --- |
| ![台北远景 · 基础模型](05_台北远景_B42.jpg) | ![台北远景 · 加入细化](05_台北远景_RGB42.jpg) |

照片来自 [2005 car traffic in Taipei](https://commons.wikimedia.org/wiki/File:2005_car_traffic_in_Taipei.jpg) · Syced · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。

图中由本组模型生成的彩色掩膜叠加在实拍照片上。底图取自 Wikimedia Commons，部分照片已等比例缩小并截取局部。

[返回项目首页](../../../) · [查看正式评测](../../)
