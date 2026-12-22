# -*- coding: utf-8 -*-
"""RF-DETR 课设组内复核。只读已存记录，不加载权重、原图或机器学习库。"""
from pathlib import Path
from statistics import mean, median, stdev
from datetime import datetime
import argparse
import bisect
import csv
import gzip
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "records"
DATA = RECORDS
RESULTS = {}
LOG = []


def require(test, message):
    if not test:
        raise ValueError(message)


def note(*args):
    value = " ".join(map(str, args))
    LOG.append(value)
    print(value)


def read_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8-sig"))


def read_rows(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_log(name):
    return [json.loads(s) for s in (DATA / name).read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_files():
    """只校验分发的实验记录，组员的输出始终放在 my_runs。"""
    digest = ROOT / "checksums.json"
    expected = json.loads(digest.read_text(encoding="utf-8"))
    require(expected and set(expected) == {x.relative_to(ROOT).as_posix() for x in RECORDS.rglob("*") if x.is_file() and x.name.lower() not in ("thumbs.db",".ds_store","desktop.ini")},
            "records 下的原始记录不齐或有多余文件。请把工作副本放在 records 以外。")
    for name, value in expected.items():
        require(fingerprint(ROOT / name) == value, f"文件不一致，请从原包另行解压核对 {name}")
    note("通过原始记录摘要校验", len(expected), "份。清单 SHA-256", fingerprint(digest))


def quantile(values, p):
    """与 NumPy 默认百分位数相同的线性插值。"""
    seq = sorted(values)
    require(len(seq) > 0 and all(math.isfinite(x) for x in seq), "分位数输入为空或有非有限值")
    x = p * (len(seq) - 1)
    a, b = math.floor(x), math.ceil(x)
    return seq[a] + (seq[b] - seq[a]) * (x - a)


def close(a, b, message, tol=1e-8):
    require(abs(float(a) - float(b)) < tol, f"{message}，复算 {a}，记录 {b}")


def summarize_matches(panel, model, kind, n_images, positives, threshold=0.40, chosen=None):
    """每张图已按 COCO 匹配。这里只复算按分数排序后的 AP，不按单图 AP 求平均。"""
    path = DATA / "matches" / (model + "_" + kind + ".json.gz")
    with gzip.open(path, "rt", encoding="ascii") as f:
        sample = json.load(f)
    require((sample["panel"], sample["method"], sample["metric"]) == (panel, model, kind), "样本或模型不一致")
    ids = [r[0] for r in sample["images"]]
    require(len(ids) == len(set(ids)) == n_images == sample["frames"], "图像数或唯一性不符")
    require(ids == sorted(ids) and sample["positives"] == positives, "图像顺序或实例数不符")
    require(sum(r[1] for r in sample["images"]) == positives, "逐图实例数不符")
    if chosen is not None:
        require(set(chosen).issubset(ids) and chosen, "抽查子集含未知图")
    ranked = []
    total = 0
    for iid, n, scores, matches in sample["images"]:
        if chosen is not None and iid not in chosen:
            continue
        require(len(scores) == len(matches) <= 100, "候选数错误")
        total += n
        ranked.extend(zip(scores, matches))
    require(total and ranked, "不能对空集或没有正例的集合计算本报告的 AP")
    # 稳定排序。分数相同的候选保持原始图像和单图内部次序。
    ranked.sort(key=lambda r: -r[0])
    scored = []
    for k in range(10):
        tp, fp = 0, 0
        rs, ps = [], []
        for score, marks in ranked:
            flag = marks[k]  # IoU = .50 + .05*k。T 命中，F 误报，- 表示忽略。
            if flag == "-":
                continue
            if flag == "T":
                tp += 1
            elif flag == "F":
                fp += 1
            else:
                raise ValueError("未知标记")
            rs.append(tp / total)
            ps.append(tp / (tp + fp))
        # COCO 在 101 个召回率位置查找向右的最大精确率，未达到的位置补零。
        ps.append(0.0)
        for idx in range(len(ps)-2, -1, -1):
            if ps[idx] < ps[idx+1]:
                ps[idx] = ps[idx+1]
        scored.append(100 * mean(ps[bisect.bisect_left(rs, j * 0.01)] for j in range(101)))
    # 下方单独复算固定阈值的点指标，它不参与上面的完整 AP。
    hit = sum(score >= threshold and marks[0] == "T" for score, marks in ranked)
    wrong = sum(score >= threshold and marks[0] == "F" for score, marks in ranked)
    return dict(method=model, metric=kind, images=n_images if chosen is None else len(chosen),
                cars=total, predictions=len(ranked), AP=mean(scored), AP50=scored[0], AP75=scored[5],
                score_min=threshold, match_IoU=0.50, TP=hit, FP=wrong, FN=total-hit,
                precision_pct=100*hit/(hit+wrong) if hit+wrong else None, recall_pct=100*hit/total,
                F1_pct=200*hit/max(1,hit+wrong+total))


def write_outputs(job):
    now = datetime.now().astimezone()
    folder = ROOT / "my_runs" / job.upper() / now.strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    for name, table in RESULTS.items():
        with (folder / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=table[0].keys())
            wr.writeheader()
            wr.writerows(table)
    note("记录复算完成。无原始图像推理，无模型训练。请另附自己的核查过程和解释。")
    provenance = [now.isoformat(), "Python " + sys.version.split()[0], "review.py SHA-256 " + fingerprint(Path(__file__)),
                  "python -I -B -X utf8 review.py " + " ".join(sys.argv[1:])]
    (folder / "run.txt").write_text("\n".join(provenance + LOG) + "\n", encoding="utf-8-sig")
    print("本次结果目录", folder.relative_to(ROOT))


def run_main(args):
    """甲：复核选轮、主结果、多种子及过滤共享序列后的结果。"""
    lock = read_json("lock.json")
    heads = read_json("heads.json")
    require(lock["primary"] == "RGB42-B" and lock["selected"] == "RGB", "主比较有变")
    selections = []
    for seed in lock["seeds"]:
        same_init, same_order = set(), set()
        for arm in ("Shape", "RGB", "Rival"):
            name = arm + str(seed)
            meta = heads[name]
            log_file = "history/" + name + ".jsonl"
            hist = read_log(log_file)
            require(fingerprint(DATA / log_file) == meta["history_sha256"], name + " 训练日志有变")
            require(len(hist) == 24 and hist[-1]["step"] == 2928, name + " 未完成")
            require(meta["params"] == 228129 and meta["dev_examples"] == 636 and meta["train_examples"] == 3876,
                    name + " 网络或训练样本数不一致")
            selected = max(hist, key=lambda row: row["dev_iou"])
            require(selected["epoch"] == meta["best_epoch"], name + " 最佳轮次不符")
            same_init.add(meta["initial"])
            same_order.add(tuple(r["order_aug_sha256"] for r in hist))
            selections.append(dict(method=name, best_epoch=selected["epoch"], selected_dev_IoU=selected["dev_iou"],
                                   last_dev_IoU=hist[-1]["dev_iou"], last_epoch=hist[-1]["epoch"],
                                   train_examples=meta["train_examples"], dev_examples=meta["dev_examples"]))
        require(len(same_init) == len(same_order) == 1, "同种子的初始化或读图翻转顺序发生变化")
    RESULTS["01_head_selection"] = selections
    wins = sum(g["Rival"][0] > g["RGB"][0] for g in lock["development"])
    note("同种子的三组初始化与样本顺序及翻转摘要一致。开发集 Rival 的相邻图边界 AP 胜过 RGB 的次数", wins, "/ 3")
    refs = {(x["model"],x["scope"],x["kind"]): x for x in read_rows("scores.csv")}
    recalc, table = [], {}
    for name in ["B"] + list(heads):
        for kind, scope, n, pos in [("mask","all",300,2770),("boundary","adjacent",256,2706)]:
            m = summarize_matches("main300",name,kind,n,pos,args.threshold)
            source = refs[name,scope,kind]
            for fld in ("AP","AP50","AP75"):
                close(m[fld],source[fld+"_pts"], name + " " + fld, 1e-6)
            if args.threshold == 0.40:
                for fld in ("TP","FP","FN","F1_pct"):
                    close(m[fld], source[fld], name + " " + fld, 1e-6)
            recalc.append(m)
            table[name,kind] = m["AP"]
    common = summarize_matches("main300","fixed","box",300,2770,args.threshold)
    for name in ["B"] + list(heads):
        close(common["AP"],refs[name,"all","box"]["AP_pts"],"共同框 AP",1e-6)
    recalc.append(common)
    RESULTS["02_metrics"] = recalc
    note("主表只用 main300。300 图整体 Mask AP，256 图全部车的 Boundary AP，固定框 AP",round(common["AP"],4))
    for name in ("B", "Shape42", "RGB42", "Rival42"):
        note(name, "Mask %.6f    Boundary %.6f" % (table[name,"mask"], table[name,"boundary"]))
    quality = []
    for arm in ("Shape", "RGB", "Rival"):
        for kind in ("mask","boundary"):
            a = [table[arm+str(s),kind] for s in lock["seeds"]]
            quality.append(dict(method=arm,metric=kind,seed42=a[0],seed73=a[1],seed101=a[2],
                                mean_AP=mean(a),sample_sd=stdev(a)))
    RESULTS["03_seeds"] = quality
    intervals = []
    for k in ("mask","boundary"):
        draws = read_rows("draws_" + k + ".csv")
        require(len(draws) == 1000, "抽样次数有误")
        diffs = [float(r["RGB42"])-float(r["B"]) for r in draws]
        lo,hi = quantile(diffs,.025),quantile(diffs,.975)
        estimate = table["RGB42",k]-table["B",k]
        for x,y in zip([estimate,lo,hi], read_json("intervals.json")[k]):
            close(x,y,k+" 区间或差值")
        intervals.append(dict(metric=k, contrast="RGB42-B", images=300 if k=="mask" else 256, delta=estimate,
                              low95=lo,high95=hi,draws=len(draws)))
        note(k, "RGB42 减 B42  %+0.4f 点，配对 95%% 区间 [%+.4f, %+.4f]" % (estimate,lo,hi))
    RESULTS["04_intervals"] = intervals
    # 以同一来源的城市与序列前缀摘要查重。复用原方法和记录，只做事后检查。
    keys = read_rows("split_keys.csv")
    before = {r["sequence_hash"] for r in keys if r["panel"] in ("train","valid","early200")}
    retained = {int(r["id"]) for r in keys if r["panel"] == "main300" and r["sequence_hash"] not in before}
    require(len(retained) == 136, "同序列排除计数变化")
    RESULTS["05_sensitivity136"] = [summarize_matches("main300",m,"mask",300,2770,args.threshold,retained)
                                    for m in ("B","RGB42")]
    note("136 图是主集内部的事后检查。固定点分数门槛",args.threshold,"仅影响 TP、FP、FN 和 P、R、F1。")


def run_fresh(args):
    """乙：仅复核新 240 图及其前 32 张图的轮换计时。"""
    cfg = read_json("training_notes.json")
    training = read_rows("training.csv")
    history = {}
    summary = []
    for side in (384,672):
        tag = str(side)
        recorded = next(r for r in training if r["training_side"]==tag)
        hist = read_log("history/T"+tag+".jsonl")
        require(len(hist)==20 and [r["step"] for r in hist]==[150*i for i in range(1,21)], "训练步数或轮次不完整")
        require(all(r["images_unique"]==r["images_seen"]==600 for r in hist),"每轮图像数有变")
        require((cfg[tag]["resolution"],cfg[tag]["seed"],cfg[tag]["position"],cfg[tag]["encoder_frozen"]) ==
                (side,42,32,True),"训练方案有变")
        top = max(hist,key=lambda r:r["val/segm_mAP_50_95"])
        require(top["epoch"]==int(recorded["best_epoch"]), "选轮不符")
        close(100*top["val/segm_mAP_50_95"], recorded["dev_mask_ap"], "开发集选轮")
        summary.append(dict(train_side=side,epoch=top["epoch"],selected_step=top["step"],
                            total_steps=hist[-1]["step"],dev_AP_at_own_side=100*top["val/segm_mAP_50_95"]))
        history[side]=hist
    require(cfg["384"]["initial"]==cfg["672"]["initial"] and cfg["384"]["annotations"]==cfg["672"]["annotations"],
            "初始参数或数据版本不同")
    require(all(a["order_sha256"]==b["order_sha256"] for a,b in zip(history[384],history[672])), "图像顺序不同")
    RESULTS["01_selection"] = summary
    note("20 轮读图顺序摘要一致，两个模型分别选中",*[r["epoch"] for r in summary],"轮。")
    metrics = {}
    for row in read_rows("fresh_scores.csv"):
        require(row["panel"]=="fresh" and int(row["positives"])==2214 and int(row["frames"])==240, "混入了其他批次")
        key=row["label"]
        m = summarize_matches("fresh240",key,"mask",240,2214)
        for field in ("AP","AP50","AP75"):
            close(m[field],row[field.replace("AP","mask")],key+" 全图 "+field)
        require(m["predictions"]==int(row["preds"]), "候选数不同")
        metrics[key]=m
    RESULTS["02_fresh_metrics"]=list(metrics.values())
    draws=read_rows("fresh_draws.csv")
    require(len(draws)==1000,"配对抽样次数不符")
    lookup={r["comparison"]:r for r in read_rows("fresh_paired.csv") if r["metric"]=="mask"}
    out=[]
    for key in ("training_at_672","refiner_on_new","refiner_vs_864_new","refiner_on_old","refiner_vs_864_old","step2100","step3000",
                "inference_384_to_672_new","inference_672_to_864_new","training_at_384","training_at_864"):
        row=lookup[key]
        require(row["panel"]=="fresh" and row["scope"]=="all" and int(row["objects"])==2214,"配对批次或指标异常")
        left,right=row["candidate"],row["reference"]
        diff=metrics[left]["AP"]-metrics[right]["AP"]
        values=[float(r[left+"__mask"])-float(r[right+"__mask"]) for r in draws]
        lo,hi=quantile(values,.025),quantile(values,.975)
        for a,b in zip((diff,lo,hi),("delta","low","high")):
            close(a,row[b],key+" "+b)
        out.append(dict(comparison=key,candidate=left,reference=right,delta=diff,low95=lo,high95=hi))
        note(left,"减",right,"%+.4f 点  [%+.4f, %+.4f]" % (diff,lo,hi))
    RESULTS["03_paired_mask"]=out
    timings=read_rows("timings.csv")
    require(len(timings)==2048,"计时记录数错误")
    stats=[]
    by_frame={}
    for ref in read_rows("timing_summary.csv"):
        method=ref["method"]
        rr=[r for r in timings if r["method"]==method]
        values=[float(r["ms"]) for r in rr]
        require(len(rr)==256 and all(math.isfinite(t) and t>0 for t in values), "计时缺失")
        for frame in range(9001,9033):
            a=[r for r in rr if int(r["frame"])==frame]
            require(sorted(int(v["rep"]) for v in a)==sorted(int(v["position"]) for v in a)==list(range(8)),
                    "轮换或重复次数不符")
            by_frame[method,frame]=median(float(r["ms"]) for r in a)
        stat=dict(method=method,images=32,measurements=len(rr),median_ms=median(values),p95_ms=quantile(values,.95))
        for field in ("median_ms","p95_ms"):
            close(stat[field],ref[field],method+" "+field)
        stats.append(stat)
    RESULTS["04_timing"]=stats
    a,b="T672_672R","T672_864"
    check_costs(by_frame, timings, stats)
    RESULTS["06_one_frame"]=[r for r in timings if int(r["frame"])==args.frame and r["method"] in (a,b)]
    note("每个计时方案 32 图各做 8 次，P95 由 256 条原始记录计算。抽查图",args.frame)
    note("逐图中位数之差与整列中位数之差是两种统计，不能互换。")


def run_cases(args):
    """仅核对主复核图的存档。车对按分数 ≥ 0.40、掩膜 IoU ≥ 0.50 预先匹配。"""
    rows = read_rows("pairs.csv")
    require(len(rows) == 3361, "主复核应包含 3,361 对相邻车")
    seen, images, shared_images = set(), set(), set()
    errors = []
    gained = lost = neither = 0
    # 同图可能有多对相邻车，必须用图号和两个标注号定位。
    examples = {(1167, 2560, 2561): (244, 166, 62),
                (1084, 1809, 1810): (138, 55, 42),
                (1116, 2111, 2112): (128, 31, 55)}
    found = {}
    for row in rows:
        key = tuple(int(row[k]) for k in ("image", "id1", "id2"))
        image, first, second = key
        size = int(row["zone_pixels"])
        require(901 <= image <= 1200 and 0 < first < second and size > 0 and key not in seen,
                f"车对重复、编号越界或接触区为空 {key}")
        seen.add(key)
        images.add(image)
        wrong = []
        for model in ("B", "RGB42"):
            count = int(row[model + "_matched"])
            n, rate = row[model + "_wrong"], row[model + "_error"]
            require(count in (0, 1, 2), f"匹配数量不合法 {key}")
            if count != 2:
                require(n == rate == "", f"未匹配两辆车时错误率应留空 {key}")
                wrong.append(None)
                continue
            n = int(n)
            require(0 <= n <= 2 * size, f"错误标签数越界 {key}")
            close(n / (2 * size), rate, f"{model} 车对错误率 {key}")
            wrong.append(n)
        b, r = wrong
        if b is None and r is None:
            neither += 1
        elif b is None:
            gained += 1
        elif r is None:
            lost += 1
        else:
            shared_images.add(image)
            errors.append((b / (2 * size), r / (2 * size)))
            if key in examples:
                found[key] = (size, b, r)

    total, common = len(rows), len(errors)
    require((len(images), len(shared_images), common, gained, lost, neither) ==
            (256, 197, 719, 74, 5, 2563), "车对匹配分组与存档不符")
    better = sum(r < b for b, r in errors)
    tied = sum(r == b for b, r in errors)
    worse = sum(r > b for b, r in errors)
    require((better, tied, worse) == (550, 64, 105), "改善、持平、退步计数不符")
    base, refined = common + lost, common + gained
    # 先按每对车自己的分母算错率，再对车对等权平均。
    eb = sum(b for b, r in errors) / common
    er = sum(r for b, r in errors) / common
    close(eb, 0.18380020162209104, "基线局部平均错误率")
    close(er, 0.13442899851321977, "细化局部平均错误率")
    require(found == examples, "请按图号和标注号检查三个案例的接触区与错误数")

    summary = [
        ("含相邻车的图", len(images), "张"), ("相邻车对", total, "对"),
        ("基线双车均匹配", base, "对"), ("细化双车均匹配", refined, "对"),
        ("基线双车均匹配率", 100 * base / total, "%"), ("细化双车均匹配率", 100 * refined / total, "%"),
        ("双车均匹配率变化", 100 * (refined - base) / total, "百分点"),
        ("仅细化达标", gained, "对"), ("仅基线达标", lost, "对"), ("两方案均未达标", neither, "对"),
        ("共同达标图数", len(shared_images), "张"), ("共同达标车对", common, "对"),
        ("共同达标中改善", better, "对"), ("共同达标中持平", tied, "对"), ("共同达标中退步", worse, "对"),
        ("共同达标的基线平均错误率", 100 * eb, "%"), ("共同达标的细化平均错误率", 100 * er, "%"),
        ("平均错误率变化", 100 * (er - eb), "百分点")]
    cases = []
    def add_case(image, ids, metric, bn, bd, rn, rd):
        cases.append({"图号": image, "标注号": ids, "指标": metric,
                      "基线分子": bn, "基线分母": bd, "基线百分数": round(100 * bn / bd, 4),
                      "细化分子": rn, "细化分母": rd, "细化百分数": round(100 * rn / rd, 4),
                      "变化（百分点）": round(100 * (rn / rd - bn / bd), 4)})
    for key in examples:
        size, b, r = found[key]
        add_case(key[0], f"{key[1]} 与 {key[2]}", "接触区错误率（越低越好）", b, 2 * size, r, 2 * size)

    car = read_json("car_1167.json")
    require((car["image_id"], car["annotation"], car["ground_truth_pixels"]) == (1167, 2560, 7745),
            "单车像素记录与图例不符")
    counts = []
    for model in ("B", "RGB42"):
        c = car[model]
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        require(min(tp, fp, fn) >= 0 and tp + fp == c["area"] and tp + fn == car["ground_truth_pixels"],
                f"{model} 单车交集与面积不一致")
        close(tp / (tp + fp + fn), c["iou"], f"{model} 单车 IoU")
        counts.extend([tp, tp + fp + fn])
    add_case(1167, "2560", "整车 IoU（越高越好）", *counts)
    require(len(car["examples"]) == 3, "图 1167 缺少像素示例")
    for pixel in car["examples"]:
        value = pixel["s"] + pixel["correction"]
        close(value, pixel["out"], "像素修正量求和", 1e-6)
        require((pixel["before"], pixel["after"]) == (int(pixel["s"] > 0), int(value > 0)),
                "像素二值判定与原记录不一致")

    RESULTS["cases_summary"] = [{"指标": k, "数值": round(v, 6), "单位": u} for k, v, u in summary]
    RESULTS["cases_examples"] = cases
    note(f"主复核 300 图中有 {len(images)} 图共 {total} 对相邻车。双车均匹配 {base} → {refined} 对，新增 {gained} 对，失去 {lost} 对。")
    note(f"共同达标 {common} 对中改善 {better}、持平 {tied}、退步 {worse}。局部错误率 {eb:.2%} → {er:.2%}，按车对等权。")
    for x in cases:
        note(f"图 {x['图号']}，标注 {x['标注号']}，{x['指标']} {x['基线百分数']:.2f}% → {x['细化百分数']:.2f}%")
    note("车对错误率用错误标签数除以两倍网格点数。单车 IoU 用交集除以并集。图 1167 的三个像素已核对。")


def check_design():
    """按原协议分别检查早期200图、主300图和后续的原图细节消融，不合并图像。"""
    early = json.loads((RECORDS / "early200" / "results.json").read_text(encoding="utf-8-sig"))
    before = early["model_stats"]
    diffs = []
    for key,scope,metric,n in [("boundary_adjacent","adjacent","boundary",171),("mask_all","all","mask",200)]:
        dc = early["intervals"][key]["D-C"]
        d = before["D"][scope][metric]
        c = before["C"][scope][metric]
        require(d["images"] == c["images"] == n, "早期实验分母错误")
        close(d["AP"] - c["AP"], dc["estimate"], "D 对 C 的差值")
        diffs.append(dict(metric=key,n=n,C=100*c["AP"],D=100*d["AP"],D_minus_C=100*dc["estimate"],
                          lower=100*dc["interval"][0], upper=100*dc["interval"][1]))
    RESULTS["06_early200"] = diffs
    note("早期 200 图，D 减 C 的预设相邻图边界 AP 变化为 %+.3f 点，区间包含 0。" % diffs[0]["D_minus_C"])
    base = RECORDS / "prior240"
    with (base / "ablation.csv").open(encoding="utf-8-sig", newline="") as f:
        ablation = {x["model"]: x for x in csv.DictReader(f)}
    with (base / "ablation_paired.csv").open(encoding="utf-8-sig", newline="") as f:
        stored = {x["left"]: x for x in csv.DictReader(f)
                  if x["kind"] == "mask" and x["scope"] == "all" and x["right"].startswith("Low")}
    table = []
    for seed in ("42", "73", "101"):
        ref = stored["RGB"+seed]
        require(ref["right"] == "Low"+seed, "消融种子不一致")
        lhs,rhs = (ablation[t+seed] for t in ("RGB", "Low"))
        require(all(x["frames"] == "240" and x["positives"] == "2265" for x in (lhs,rhs,ref)),
                "原图消融须用 prior240")
        effect = float(lhs["mask"]) - float(rhs["mask"])
        close(effect,ref["difference"],"原图消融差值")
        table.append(dict(seed=seed,RGB_mask_AP=lhs["mask"],Low_mask_AP=rhs["mask"],
                          delta=effect,stored_low95=ref["lo"],stored_high95=ref["hi"]))
    RESULTS["07_prior240"] = table
    note("前 240 图，RGB 相对 Low 的 Mask AP 差值（42、73、101）",*[f"{r['delta']:+.3f}" for r in table])
    note("早期和前 240 图只从原评分复算差值，区间沿用原表。主实验 AP 及区间另由匹配记录和抽样表复算。")


def check_costs(by_frame, timings, stats):
    """用实际的 8 次轮换记录，分别计算总体中位、P95 以及逐图中位时差。"""
    m = {r["method"]: r for r in stats}
    r, b, h = "T672_672R", "T672_672", "T672_864"
    crops = read_rows("crops.csv")
    require([int(x["frame"]) for x in crops] == list(range(9001,9241)), "裁剪统计图号不符")
    for tag in ("T384_672R",r):
        total = sum(int(x[tag]) for x in crops)
        per_image = mean(int(x[tag])*int(x["conv_macs_per_crop"]) for x in crops)/1e9
        require(all(int(x["crops"])==int(crops[int(x["frame"])-9001][tag]) for x in timings if x["method"]==tag), "裁剪数与计时不一致")
        note(tag,"新 240 图共裁剪",total,"次，平均每图仅细化器卷积 %.3f GMAC。" % per_image)
    for k in [b,h]:
        inc = m[r]["median_ms"] - m[k]["median_ms"]
        tail = m[r]["p95_ms"] - m[k]["p95_ms"]
        note("细化相对",k,"总体中位数变化 %+.3f ms (%+.1f%%)，P95 变化 %+.3f ms。" %
             (inc,100*inc/m[k]["median_ms"],tail))
    costs = []
    for frame in range(9001,9033):
        counts = {int(x["crops"]) for x in timings if x["method"] == r and int(x["frame"]) == frame}
        require(len(counts)==1, f"图 {frame} 裁剪数有变")
        costs.append(dict(frame=frame,crops=counts.pop(),direct672_ms=by_frame[b,frame],
                          refined672_ms=by_frame[r,frame],direct864_ms=by_frame[h,frame],
                          refined_minus_864_ms=by_frame[r,frame]-by_frame[h,frame]))
    RESULTS["05_frame_medians"] = costs
    slower = [z["refined_minus_864_ms"] for z in costs]
    reference = next(x for x in read_rows("timing_delta.csv") if x["candidate"]==h and x["reference"]==r)
    close(-median(slower),reference["paired_median_ms"],"同图配对时差")
    note("逐图先取中位数，再比较细化减 864。32 张里细化更快的有",sum(x<0 for x in slower),
         "张。逐图时差中位数为 %+.3f ms。" % median(slower))
    note("分组时间只用于观察本机上的变化，不用作实时切换阈值。")


def main():
    global DATA
    cli = argparse.ArgumentParser(description="RF-DETR 组内复核，仅读本地记录。默认校验，不触发模型。")
    cli.add_argument("job",nargs="?",choices=["check","a","b","c"],default="check",
                     help="check 完整性，a 主实验及消融，b 分辨率及计时，c 车对和像素")
    cli.add_argument("--threshold",type=float,help="甲的固定分数门槛，默认 0.40，范围 0 到 1")
    cli.add_argument("--frame",type=int,help="乙要抽查的图号，默认 9001，范围 9001 到 9032")
    args=cli.parse_args()
    if args.threshold is not None and (args.job!="a" or not 0<=args.threshold<=1):
        cli.error("--threshold 仅用于 a，须在 0 到 1 之间")
    if args.frame is not None and (args.job!="b" or not 9001<=args.frame<=9032):
        cli.error("--frame 仅用于 b，图号须在 9001 到 9032 之间")
    if args.threshold is None:
        args.threshold=0.40
    if args.frame is None:
        args.frame=9001
    check_files()
    if args.job=="check":
        print("记录完整。请在 review.py 后指定 a、b 或 c 进行对应复核。")
        return
    job,args_name={"a":(run_main,"main300"),"b":(run_fresh,"fresh240"),
                   "c":(run_cases,"main300")}[args.job]
    DATA=RECORDS / args_name
    note("任务",args.job.upper(),"| 计算来源",args_name,"| 只读已存实验")
    job(args)
    if args.job=="a":
        check_design()
    write_outputs(args.job)


if __name__=="__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, IndexError, StopIteration) as exc:
        sys.exit(f"复核中止。请确认已完整解压并保留原始记录。{exc}")
