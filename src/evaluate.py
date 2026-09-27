"""Evaluate the detector on the geographic validation and test splits.

The score threshold is chosen once, on the validation split (maximum mean F1 over the kiln
types present), then applied unchanged to the test split and to the Bangladesh-only test chips.
"""
import json, sys
import numpy as np
from ultralytics import YOLO

W = sys.argv[1] if len(sys.argv) > 1 else "/content/runs/kiln/weights/best.pt"
DS = "/content/ds"
NAMES = ["CFCBK", "FCBK", "Zigzag"]


def run(model, data, split):
    m = model.val(data=data, split=split, imgsz=512, batch=256, conf=0.001, iou=0.7, plots=False, verbose=False)
    return m.box


def at(box, thr):
    i = int(np.argmin(np.abs(box.px - thr)))
    out = {"mAP50": round(float(box.map50), 4), "mAP50_95": round(float(box.map), 4), "per_type": {}}
    for j, c in enumerate(box.ap_class_index):
        out["per_type"][NAMES[c]] = {"precision": round(float(box.p_curve[j, i]), 4),
                                     "recall": round(float(box.r_curve[j, i]), 4),
                                     "AP50": round(float(box.ap50[j]), 4)}
    return out


model = YOLO(W)
val = run(model, f"{DS}/kilns.yaml", "val")
mean_f1 = val.f1_curve.mean(0)
thr = float(val.px[int(np.argmax(mean_f1))])
res = {"threshold_from_val": round(thr, 3), "val": at(val, thr)}
res["test"] = at(run(model, f"{DS}/kilns.yaml", "test"), thr)
res["test_bangladesh"] = at(run(model, f"{DS}/kilns_bd.yaml", "test"), thr)
json.dump(res, open("/content/out/metrics.json", "w"), indent=1)
print(json.dumps(res, indent=1))
