# 补充实验索引

主实验和运行环境见 [工程说明](../README.md)。组员日常复核用已整理的评分表和小组复核脚本。此处保留历史实现以便核查方法。不同批次不得直接相减、合并求平均或互换结论。

| 历史名称 | 数据范围 | 主要问题 |
|---|---|---|
| old300 | 主复核 300 张，2,770 辆 | 固定 B42 候选后修正掩膜 |
| prior、旧脚本中的 new240 | 前 240 张，7001–7240，2,265 辆 | 消融、原图信息、部署和耗时 |
| fresh | 新 240 张，9001–9240，2,214 辆 | 384 与 672 训练、384/672/864 推理对照 |

两批 240 图分别有 202 和 198 张含相邻汽车。边界 AP 取相应子集的全部汽车。整批 Mask AP 各用本批 240 张。旧文件 new240 的含义是 prior，不能按名字理解为此处的 fresh。

## 免训练的名单恢复与已有预测评分

从上级源码根目录运行。只恢复样本清单需要原始 Cityscapes 两份 ZIP。脚本读取压缩包目录和条目头部，排除试跑、正式划分及更早补测的拍摄序列，校验有序名单。若原始 ZIP 的条目顺序或版本不符会停止。按实际存放位置修改路径。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$zip = '.\datasets\Cityscapes'
& $py -I -B -X utf8 .\supplement\rebuild_split.py --archives $zip
~~~

如已有 fresh 存档预测，再使用下面的命令。路径需包含 T384、T672 两个子目录，另需已安装依赖和原始 ZIP。仅按原协议核算四个主要设置的 Mask AP 和 Box AP，检查固定候选，不改历史结果。

~~~powershell
$pred = '.\archives\resolution_train\local\pred\fresh'
& $py -I -B -X utf8 .\supplement\score_fresh.py --archives $zip --predictions $pred
~~~

score_fresh.py 不指定模式时只核对名单。另一个互斥选项 --fit672 接收历史训练目录，会启动 GPU 推理，需要 B42、RGB42、fit672/best.pt、原工程数据与完整日志。此次打包未重跑 GPU 推理。这些本地档案不随源码分发。

## 前 240 图的消融与计算成本

下列路径相对于 original/lab_review。底层模型固定为 B42。已有的 Shape、RGB 共 6 份细化权重与新增的 6 种消融各 3 个种子合计 24 份，再加未细化基线。原图细节主比较为 RGB42 减 Low42。

| 文件 | 核查要点 |
|---|---|
| experiment.py、extra_plan.py、dataset.py | 定义划分、方案与标注读取。test_conditions.py 参与历史方案校验 |
| fit.py | **高成本训练，组员勿运行**。6 个变体共 18 次局部训练，复用主工程训练循环 |
| ablate.py、evaluate.py、contrasts.py | 固定预测及裁剪顺序，整图评分和配对重抽 |
| deploy.py、filters.py、time_score.py、cost_followup.py | 比较推理方案和门槛。首 32 图各测 8 次，另 208 图各测 4 次 |
| head_work.py、target_hint.py | 每个局部卷积乘加量和目标身份提示诊断 |
| pixels.py、locality.py、one_pixel.py | 包含主复核局部和图 1167 的补充诊断，按脚本指定批次使用 |

## 新 240 图的训练与推理分辨率

以下文件位于 original。训练尺寸和推理尺寸是两个变量。没有训练 864 模型。

- design.py 定义新批次和主比较。train_input.py、bounded_fit.py 属于**高成本训练脚本，组员勿运行**。两组从同一官方初始参数微调，固定种子 42、有效批量 4、20 轮，主比较统一用 672 推理。
- inputs.py、infer.py、panels.py、score_panel.py、paired.py 对应训练核对、推理、分组、评分和配对区间。672 加细化复用已锁定 RGB42。replay_pair.py 独立复算两个未细化的方案。
- measure.py 取 fresh 前 32 张，每方案每张 8 次。中位数和 P95 用各自 256 次测量，另计算同图配对时差。显存反映两份基础权重和细化器同时驻留。
- defense136.py 仅复核旧 300 图中去掉与早期 200 图共享拍摄序列后剩余的 136 张。它不参与上述两批 240 图。

## 版本与路径

本版补齐前 240 图的训练、消融、评分、配对、计算量和计时源码及其本地依赖。original/lab_review/experiment.py 与 original/replay_pair.py 默认按自身位置寻找本源码根目录和 datasets/Cityscapes，仍可用 RFDETR_PROJECT 与 CITYSCAPES_ZIPS 环境变量指定实际目录。original/defense136.py 默认指向本工程，也可指定 --repo。

原历史流程还依赖未分发的多批清单、训练日志、参数、原始 ZIP、160 图方案和预测缓存。部分历史脚本导入时会创建本地目录。请勿把 original 作为一键复跑入口。路径适配改变了三个历史脚本的文件摘要，主工程锁定文件和脚本原有的完整性检查不变。原机存档自带的摘要只匹配当时的代码，若要逐字节验收，使用原实验归档，不要替换旧记录或取消校验。
