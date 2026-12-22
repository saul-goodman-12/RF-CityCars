// 单类 COCO Mask AP。输入由 make_matches.py 对每张图执行原生分辨率的匹配后生成。
// selected 可为无后缀的图名数组或 Set。所有 AP 和比率用 0 到 100 表示。
function carMetrics(table, selected = null, threshold = 0.40) {
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
    throw new RangeError("置信度门槛必须在 0 和 1 之间");
  }
  const keys = Object.keys(table).sort((x, y) => table[x].id - table[y].id);
  const ids = new Set(selected == null ? keys : selected);
  const chosen = keys.filter(key => ids.has(key));
  if (chosen.length !== ids.size) throw new Error("所选图号不在这批数据里");
  let n = 0;
  const records = [];
  for (const key of chosen) {
    n += table[key].n;
    records.push(...table[key].d);
  }
  // 稳定排序。同分时先按图号，再按同图预测顺序。忽略匹配既不增加 TP 也不增加 FP。
  records.sort((a, b) => b[0] - a[0]);
  let TP = 0, FP = 0;
  for (const [score, hits, misses] of records) {
    if (score < threshold) break;
    TP += hits & 1;
    FP += misses & 1;
  }
  // AP 使用全部候选。10 个 IoU 门槛在两列整数中各占一位，最低位表示 IoU 0.50。
  const aps = Array(10).fill(null);
  if (n > 0) {
    const recall = new Float64Array(records.length);
    const precision = new Float64Array(records.length + 1);
    for (let t = 0; t < 10; ++t) {
      let tp = 0, fp = 0;
      for (let i = 0; i < records.length; ++i) {
        tp += (records[i][1] >> t) & 1;
        fp += (records[i][2] >> t) & 1;
        recall[i] = tp / n;
        precision[i] = tp / (tp + fp + Number.EPSILON);
      }
      for (let i = records.length - 1; i >= 0; --i) {
        precision[i] = Math.max(precision[i], precision[i + 1]);
      }
      // 与 numpy.linspace(0, 1, 101) 同序乘步长。超过最大召回率的采样点精确率为零。
      let sum = 0, j = 0;
      for (let k = 0; k <= 100; ++k) {
        while (j < records.length && recall[j] < k * 0.01) ++j;
        sum += precision[j];
      }
      aps[t] = sum * 100 / 101;
    }
  }
  return {
    images: chosen.length, positives: n, candidates: records.length,
    AP: n ? aps.reduce((a, b) => a + b, 0) / 10 : null, AP50: aps[0], AP75: aps[5], aps,
    TP, FP, FN: n - TP,
    precision: TP + FP ? 100 * TP / (TP + FP) : null,
    recall: n ? 100 * TP / n : null, F1: n + TP + FP ? 200 * TP / (n + TP + FP) : null
  };
}
if (typeof module !== "undefined" && module.exports) module.exports = carMetrics;
