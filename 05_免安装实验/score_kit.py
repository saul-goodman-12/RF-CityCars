"""Score one complete 12-image predict.py run using the included KITTI car labels."""
import argparse
import csv
import io
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent/'03_工程源码')]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True,help='单次 12 张 KITTI 推理的时间戳目录')
    a=p.parse_args()
    from make_matches import ground_truth,read_predictions
    from citycars_lab.metrics import evaluate
    gt=ground_truth(ROOT/'samples')
    info=json.loads((a.run/'run.json').read_text(encoding='utf-8-sig'))
    ids=[row['id'] for row in gt['images']]
    if len(ids)!=12 or info['files']!=12 or sum(1 for row in gt['annotations'] if not row['iscrowd'])!=107:
        p.error('请输入本包 12 张 KITTI 图的完整单次推理目录。其他数据请单独计分。')
    pred=read_predictions(a.run,gt,(info['detector'],info['inference_size'],info['refiner']))
    results=[]
    for name,items in pred.items():
        m=evaluate(gt,items,'mask',{'all':ids})[0]['all']
        r={'dataset':'KITTI-12','images':len(ids),'cars':m['positives'],'model':info['detector'],
           'size':info['inference_size'],'head':info['refiner'] if name=='refined' else '',
           'method':name,'Mask_AP':m['AP']*100,'AP50':m['AP50']*100,'AP75':m['AP75']*100,
           'score_min':0.40,'match_IoU':0.5,'TP':m['TP'],'FP':m['FP'],'FN':m['FN']}
        results.append(r)
        print(f"KITTI 12 图 | {name} | Mask AP {r['Mask_AP']:.3f} | AP50 {r['AP50']:.3f} | AP75 {r['AP75']:.3f}")
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
    dest=a.run/'kit_scores.csv'
    payload=buf.getvalue().encode('utf-8-sig')
    if not dest.exists():
        with dest.open('xb') as out:out.write(payload)
    elif dest.read_bytes()!=payload:
        p.error('已有不同的 kit_scores.csv，未覆盖，请另存后再运行。')
    print('已核对图像与标注。仅为 KITTI 练习结果，不能代替 Cityscapes 主实验。文件',dest)

if __name__=='__main__':
    try:main()
    except (ImportError,OSError,KeyError,ValueError,IndexError,TypeError) as e:
        raise SystemExit(f'评分未完成。请检查推理依赖和完整的 12 图输出。{e}') from e
