"""Build the CEERS manifests used in the experiment.

Downloads the public catalogue of Ferreira et al. (2023) and joins it to our split (data/ceers_split_ids.csv).
The images are not public and are not downloaded: --rgb-dir must contain <unique_id>.png files (see the README).

  python prepare_ceers.py --rgb-dir /path/to/rgb_png [--f444w-dir /path/to/f444w_png]

Writes data/ceers.csv (train, val, test), data/ceers_ambiguous.csv and, with --f444w-dir, data/ceers_f444w.csv.
"""
import argparse
import csv
import hashlib
import os
import urllib.request
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
CATALOGUE_URL = ('https://raw.githubusercontent.com/astroferreira/CEERS_EPOCHS_MORPHO/'
                 '0d4c50d/aggregated_classifications.csv')
CATALOGUE_SHA256 = 'c86ef18b322ae95d0a9f842eb6dce05d15a982eba36e5723fc548b657dea42da'


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def get_catalogue():
    path = os.path.join(DATA, 'aggregated_classifications.csv')
    if not os.path.isfile(path):
        print('downloading', CATALOGUE_URL)
        data = urllib.request.urlopen(CATALOGUE_URL).read()
        with open(path, 'wb') as f:
            f.write(data)
    assert sha256(open(path, 'rb').read()) == CATALOGUE_SHA256, f'{path} is not the version used here; delete it and rerun'
    with open(path, newline='') as f:
        return {r['unique_id']: r for r in csv.DictReader(f)}


def write(name, rows):
    path = os.path.join(DATA, name)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(path)
    for s in sorted({r['split'] for r in rows}):
        sub = [r for r in rows if r['split'] == s]
        digest = hashlib.sha256()
        for r in sub:
            digest.update(open(r['image'], 'rb').read())
        same = digest.hexdigest() == IMAGE_SHA256[s]
        print(f"  {s}: {len(sub)} galaxies {dict(Counter(r['class'] for r in sub))} |",
              'images identical to ours' if same else 'NOTE: images differ from the ones we used, so results will differ')


# fingerprint of the image files of each set, in the order of the manifest
IMAGE_SHA256 = {
    'train': 'a6644b241e01f05e47564eb4e11744dfbefc6e7be571714e33c69d0f46f5714e',
    'val': '92b7b91bc2027b98c4b68b602ba21f3ba472375cbb6980e809038fb363ec7329',
    'test': '6007b186a29d96bf820e743f5218786cb72cb1b327cdbf6116f97d6e57408eb1',
    'ambiguous': '1e0c7c4ad02b686a4104ffb101c8c7a9a54a035679e20bc4c443c8a602ed75a8',
    'f444w': '00b34596007ff0fadcf1287361273806247bca1126292947c8d243768ec54b17',
}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rgb-dir', required=True)
    ap.add_argument('--f444w-dir')
    A = ap.parse_args()
    cat = get_catalogue()
    with open(os.path.join(DATA, 'ceers_split_ids.csv'), newline='') as f:
        split = list(csv.DictReader(f))
    rgb, f444w = os.path.abspath(A.rgb_dir), os.path.abspath(A.f444w_dir) if A.f444w_dir else None

    main_rows = [{'unique_id': r['unique_id'], 'image': os.path.join(rgb, r['unique_id'] + '.png'),
                  'class': cat[r['unique_id']]['class'], 'split': r['split']} for r in split if r['split'] != 'ambiguous']
    amb_rows = [{'unique_id': r['unique_id'], 'image': os.path.join(rgb, r['unique_id'] + '.png'), 'class': '',
                 'split': 'ambiguous', **{k: cat[r['unique_id']][k] for k in ('dsk_frac', 'sph_frac', 'pec_frac', 'num_good_votes')}}
                for r in split if r['split'] == 'ambiguous']
    missing = [r['image'] for r in main_rows + amb_rows if not os.path.isfile(r['image'])]
    assert not missing, f'{len(missing)} RGB images missing, e.g. {missing[:3]}'
    assert not {r['unique_id'] for r in main_rows} & {r['unique_id'] for r in amb_rows}
    write('ceers.csv', main_rows)
    write('ceers_ambiguous.csv', amb_rows)
    if f444w:
        rows = [{**r, 'image': os.path.join(f444w, r['unique_id'] + '.png'), 'split': 'f444w'}
                for r in main_rows if r['split'] == 'test']
        write('ceers_f444w.csv', [r for r in rows if os.path.isfile(r['image'])])   # 13 test galaxies have no F444W image
