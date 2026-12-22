"""Pre-specify practical comparisons before looking at labels or scores of the new sample."""
from experiment import verify,sha,OUT,save,read,BASE
SRC={24:1,25:1,33:2,26:3,32:4,28:6,31:7,27:8}
COCO={1:'person',2:'bicycle',3:'car',4:'motorcycle',6:'bus',7:'train',8:'truck'}
MULTI=[(1,2,3),(4,6,7,8)]
SIZES=[384,672,864]
TIMING=['B384','Gate384','RGB384','B672','Gate672','RGB672','B864','Guided384']
def confirm():
    x=read(OUT/'practical.json')
    assert x['plan']==sha(OUT/'plan.json') and x['protocol']==sha(__file_path())
    assert x['frozen_A']==sha(BASE/'weights/rf-detr-seg-small.pt')
    return x
def __file_path():
    from pathlib import Path
    return Path(__file__)
if __name__=='__main__':
    p=verify()
    if not (OUT/'practical.json').exists():
        save(OUT/'practical.json',dict(
            plan=sha(OUT/'plan.json'),protocol=sha(__file_path()),frozen_A=sha(BASE/'weights/rf-detr-seg-small.pt'),
            status='Additional exploratory deployment and robustness checks. Defined after the old 300-image analysis, before use of 240-image labels or predictions. Not primary endpoints.',
            names=COCO,source=SRC,multi_groups=MULTI,detector_inputs=SIZES,
            transfer='Run original 3-class comparison then also evaluate 4 other mapped foreground classes separately as stress tests. Original COCO model A at 384 + fixed car RGB42. Keep all class, score, box, index values. Report counts and uncertainty. Sparse classes will not support population conclusions. Cityscapes rider mapped to COCO person.',
            Gate='At 384/672 only apply RGB42 to candidates at score >=.40 instead of .20. Keep all original predictions, unmodified if skipped. This is NOT deleting low-score detections.',
            Guided='No training. Local grayscale guided image filter using native ROI image scaled to [0,1] to guide native coarse mask. Radius 8 and eps 0.01, threshold >.5, reflect-101 borders. One setting; no hyperparameter search.',
            timing=TIMING,schedule='First 32 files, 8 rounds at batch 1 in Latin rotation on each frame, warmed-up, shared models, no parallel training, CUDA synchronization. Includes preprocessing, detector, postprocessing, optional refinement. Excludes file decoding, metric encoding and rendering. Median and p95 and paired timing by image. Timing-only contrasts no model selection.',
            resolution='Also test B864, a larger multiple of 96, to check the accuracy/cost comparison at higher resolution. Each competing resolution can change detections.',
            metric='COCO style single-class AP points. For each variant score all frames and boundary AP in frames having adjacent cars. Box-matched local pair error at score >=.4, IoU >=.5. Correctness checks: direct mask AP vs pycocotools, fixed boxes and scores, same held-out filenames in all arms.'))
    print(confirm()['plan'])
