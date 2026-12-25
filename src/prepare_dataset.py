"""Build the YOLO-OBB dataset folders with the geographic split (symlinked images, copied labels)."""
import argparse
import os
import textwrap

import geopandas as gpd

from geo_split import CLASSES, assign, chip_table


def prepare_dataset(
    skdb_root="/content/skdb",
    ds_root="/content/ds",
    adm0_path="/content/raw/bgd_admin0.shp",
    splits_out="/content/out/chip_splits.csv",
):
    """Build geographically split YOLO-OBB directories and dataset YAML manifests."""
    raw_chips = chip_table(skdb_root)
    df = assign(raw_chips)
    dropped = len(raw_chips) - len(df)
    # Bangladesh flag from the OCHA COD-AB adm0 polygon
    bd = gpd.read_file(adm0_path).to_crs(4326).union_all()
    pts = gpd.GeoSeries(gpd.points_from_xy(df.lon, df.lat), crs=4326)
    df["in_bd"] = pts.within(bd).values
    splits_dir = os.path.dirname(splits_out)
    if splits_dir:
        os.makedirs(splits_dir, exist_ok=True)
    df.to_csv(splits_out, index=False)
    for s in ["train", "val", "test"]:
        for sub in ["images", "labels"]:
            os.makedirs(f"{ds_root}/{sub}/{s}", exist_ok=True)
    for r in df.itertuples():
        src_img = os.path.abspath(f"{skdb_root}/{r.orig_split}/images/{r.stem}.png")
        dst = f"{ds_root}/images/{r.split}/{r.stem}.png"
        if not os.path.exists(dst):
            os.symlink(src_img, dst)
        lab = f"{skdb_root}/{r.orig_split}/yolo_obb_labels/{r.stem}.txt"
        label_text = ""
        if os.path.exists(lab):
            with open(lab) as fh:
                label_text = fh.read()
        with open(f"{ds_root}/labels/{r.split}/{r.stem}.txt", "w") as fh:
            fh.write(label_text)
    # BD-only test subset
    os.makedirs(f"{ds_root}/lists", exist_ok=True)
    bdt = df[(df.split == "test") & df.in_bd]
    with open(f"{ds_root}/lists/test_bd.txt", "w") as fh:
        fh.write("\n".join(f"{ds_root}/images/test/{s}.png" for s in bdt.stem))
    with open(f"{ds_root}/kilns.yaml", "w") as fh:
        fh.write(
            textwrap.dedent(f"""
                path: {ds_root}
                train: images/train
                val: images/val
                test: images/test
                names: {{0: CFCBK, 1: FCBK, 2: Zigzag}}
            """).lstrip()
        )
    with open(f"{ds_root}/kilns_bd.yaml", "w") as fh:
        fh.write(
            textwrap.dedent(f"""
                path: {ds_root}
                train: images/train
                val: images/val
                test: lists/test_bd.txt
                names: {{0: CFCBK, 1: FCBK, 2: Zigzag}}
            """).lstrip()
        )
    return df, dropped


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build geographically split YOLO-OBB dataset from SentinelKilnDB.")
    ap.add_argument("--skdb", default="/content/skdb", help="Path to SentinelKilnDB root directory")
    ap.add_argument("--ds", default="/content/ds", help="Output YOLO-OBB dataset directory")
    ap.add_argument("--adm0", default="/content/raw/bgd_admin0.shp", help="Path to Bangladesh adm0 shapefile")
    ap.add_argument("--splits-out", default="/content/out/chip_splits.csv", help="Output chip_splits CSV path")
    args = ap.parse_args(argv)
    df, dropped = prepare_dataset(args.skdb, args.ds, args.adm0, args.splits_out)
    summ = df.groupby("split")[["n", *CLASSES]].sum().assign(chips=df.groupby("split").size())
    summ_bd = df[df.in_bd].groupby("split")[["n", *CLASSES]].sum().assign(chips=df[df.in_bd].groupby("split").size())
    print(summ)
    print("BD:")
    print(summ_bd)
    print("dropped edge chips:", dropped)


if __name__ == "__main__":
    main()
