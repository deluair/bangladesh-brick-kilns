"""Build the YOLO-OBB dataset folders with the geographic split (symlinked images, copied labels)."""
import os, sys, subprocess, textwrap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo_split import chip_table, assign, CLASSES
import pandas as pd, geopandas as gpd
ROOT = '/content/skdb'; DS = '/content/ds'
df = assign(chip_table(ROOT))
# Bangladesh flag from the OCHA COD-AB adm0 polygon
bd = gpd.read_file('/content/raw/bgd_admin0.shp').to_crs(4326).union_all()
pts = gpd.GeoSeries(gpd.points_from_xy(df.lon, df.lat), crs=4326)
df['in_bd'] = pts.within(bd).values
df.to_csv('/content/out/chip_splits.csv', index=False)
for s in ['train', 'val', 'test']:
    for sub in ['images', 'labels']:
        os.makedirs(f'{DS}/{sub}/{s}', exist_ok=True)
for r in df.itertuples():
    src_img = f'{ROOT}/{r.orig_split}/images/{r.stem}.png'
    dst = f'{DS}/images/{r.split}/{r.stem}.png'
    if not os.path.exists(dst): os.symlink(src_img, dst)
    lab = f'{ROOT}/{r.orig_split}/yolo_obb_labels/{r.stem}.txt'
    open(f'{DS}/labels/{r.split}/{r.stem}.txt', 'w').write(open(lab).read() if os.path.exists(lab) else '')
# BD-only test subset
os.makedirs(f'{DS}/lists', exist_ok=True)
bdt = df[(df.split == 'test') & df.in_bd]
open(f'{DS}/lists/test_bd.txt', 'w').write('\n'.join(f'{DS}/images/test/{s}.png' for s in bdt.stem))
open(f'{DS}/kilns.yaml', 'w').write(textwrap.dedent(f'''
    path: {DS}
    train: images/train
    val: images/val
    test: images/test
    names: {{0: CFCBK, 1: FCBK, 2: Zigzag}}
    '''))
open(f'{DS}/kilns_bd.yaml', 'w').write(textwrap.dedent(f'''
    path: {DS}
    train: images/train
    val: images/val
    test: lists/test_bd.txt
    names: {{0: CFCBK, 1: FCBK, 2: Zigzag}}
    '''))
summ = df.groupby('split')[['n'] + CLASSES].sum().assign(chips=df.groupby('split').size())
summ_bd = df[df.in_bd].groupby('split')[['n'] + CLASSES].sum().assign(chips=df[df.in_bd].groupby('split').size())
print(summ); print('BD:'); print(summ_bd)
print('dropped edge chips:', 114300 - len(df))
