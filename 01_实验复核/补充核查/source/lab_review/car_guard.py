"""Restrict mask refinement to the chosen car label. Call on postprocessed instances before any overlays."""
def car_view(raw,*,car_label):
    """Map just the selected class to 0 in a temporary view used only by the project's compact cropper."""
    if type(car_label) is not int or car_label<0:raise ValueError('Supply the car label in raw["labels"]')
    if raw['labels'].ndim!=1:raise ValueError('Expected a single image of postprocessed instances')
    return dict(raw,labels=(raw['labels']!=car_label).long())
def refine_cars(raw,rgb,head,*,car_label):
    """Modify selected masks in place, retaining raw labels/scores/boxes, and return the number processed.

    For the unmodified postprocessor in this project, A (COCO) uses 3 and B42 (car only) uses 0.
    Do not apply a global suppression or mask-dependent re-ranking after this operation if unchanged
    non-car outputs are required. Preserve the original raw dictionary to read labels and boxes.
    """
    from citycars_tools.fast import adjust_rgb
    return adjust_rgb(car_view(raw,car_label=car_label),rgb,head,'rgb')
