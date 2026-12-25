"""Evaluate the detector on the geographic validation and test splits.

The score threshold is chosen once, on the validation split (maximum mean F1 over the kiln
types present), then applied unchanged to the test split and to the Bangladesh-only test chips.
"""
import argparse
import json
import os

import numpy as np

NAMES = ["CFCBK", "FCBK", "Zigzag"]


def run(model, data, split):
    m = model.val(data=data, split=split, imgsz=512, batch=256, conf=0.001, iou=0.7, plots=False, verbose=False)
    return m.box


def select_threshold(box):
    """Choose the confidence threshold maximising mean F1 over classes present."""
    px = np.asarray(box.px, dtype=np.float64)
    if px.size == 0:
        raise ValueError("evaluation box has empty threshold axis px")
    if not np.isfinite(px).all():
        raise ValueError("evaluation box threshold axis px must be finite")
    f1_curve = np.asarray(box.f1_curve, dtype=np.float64)
    if f1_curve.ndim != 2 or f1_curve.shape[1] != px.size:
        raise ValueError(f"f1_curve shape {f1_curve.shape} does not match px length {px.size}")
    finite = np.isfinite(f1_curve)
    counts = finite.sum(axis=0)
    if not (counts > 0).any():
        raise ValueError("validation f1_curve contains no finite values")
    sums = np.where(finite, f1_curve, 0.0).sum(axis=0)
    mean_f1 = np.where(counts > 0, sums / np.where(counts > 0, counts, 1), -np.inf)
    return float(px[int(np.argmax(mean_f1))])


def at(box, thr):
    px = np.asarray(box.px, dtype=np.float64)
    if px.size == 0:
        raise ValueError("evaluation box has empty threshold axis px")
    if not np.isfinite(px).all():
        raise ValueError("evaluation box threshold axis px must be finite")
    if not (np.isfinite(thr) and 0.0 <= thr <= 1.0):
        raise ValueError(f"threshold must lie in [0, 1], got {thr}")
    i = int(np.argmin(np.abs(px - thr)))
    out = {"mAP50": round(float(box.map50), 4), "mAP50_95": round(float(box.map), 4), "per_type": {}}
    for j, c in enumerate(box.ap_class_index):
        cid = int(c)
        if not (0 <= cid < len(NAMES)):
            raise ValueError(f"class index {cid} out of range for {NAMES}")
        out["per_type"][NAMES[cid]] = {
            "precision": round(float(box.p_curve[j, i]), 4),
            "recall": round(float(box.r_curve[j, i]), 4),
            "AP50": round(float(box.ap50[j]), 4),
        }
    return out


def evaluate_model(weights, ds_root="/content/ds", out_path="/content/out/metrics.json"):
    from ultralytics import YOLO

    model = YOLO(weights)
    val = run(model, f"{ds_root}/kilns.yaml", "val")
    thr = select_threshold(val)
    res = {"threshold_from_val": round(thr, 3), "val": at(val, thr)}
    res["test"] = at(run(model, f"{ds_root}/kilns.yaml", "test"), thr)
    res["test_bangladesh"] = at(run(model, f"{ds_root}/kilns_bd.yaml", "test"), thr)
    if out_path:
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w") as fh:
            json.dump(res, fh, indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate YOLO11s-OBB on validation, test, and Bangladesh test splits.")
    ap.add_argument("weights", nargs="?", default="/content/runs/kiln/weights/best.pt", help="Path to best.pt")
    ap.add_argument("--ds", default="/content/ds", help="Dataset directory containing kilns.yaml and kilns_bd.yaml")
    ap.add_argument("--out", default="/content/out/metrics.json", help="Output metrics JSON path")
    args = ap.parse_args(argv)
    res = evaluate_model(args.weights, ds_root=args.ds, out_path=args.out)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
