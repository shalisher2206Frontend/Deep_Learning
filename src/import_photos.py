"""Copy your phone photos into data/, smaller, with GPS location removed.

Put the original photos like this (one folder per PHYSICAL banknote):

  raw/test/1000/noteA/IMG_0001.jpg ...      <- your test photos
  raw/test/1000/noteB/...
  raw/train_raw/1000/noteK/...              <- your own training photos (other notes!)

Then run:   python src/import_photos.py raw/test       data/test
            python src/import_photos.py raw/train_raw  data/train_raw

Result: data/test/1000/noteA_01.jpg, noteA_02.jpg, ...
- longest side becomes 1280 px (a 4 MB photo becomes about 0.3 MB)
- camera, date and orientation stay in the metadata (EXIF); GPS location is removed
- the folder name (noteA) becomes the group, so one banknote never ends up in two splits
Keep the originals in raw/ on your laptop (raw/ is not uploaded) to show at the defense.
"""
import argparse
from pathlib import Path

from PIL import Image

from common import CLASSES, IMAGE_EXTENSIONS

GPS_TAG = 0x8825
MAX_SIDE = 1280


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)

    total = 0
    for label in CLASSES:
        for note_dir in sorted(p for p in (src / label).glob("*") if p.is_dir()):
            group = note_dir.name.replace("_", "-")   # "_" is reserved for the counter
            photos = sorted(p for p in note_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
            for n, p in enumerate(photos, 1):
                out = dst / label / f"{group}_{n:02d}.jpg"
                if out.exists():
                    raise SystemExit(f"{out} already exists. Never overwrite data files.")
                img = Image.open(p)
                exif = img.getexif()
                exif.pop(GPS_TAG, None)               # privacy: no location
                img = img.convert("RGB")
                img.thumbnail((MAX_SIDE, MAX_SIDE))
                out.parent.mkdir(parents=True, exist_ok=True)
                img.save(out, quality=90, exif=exif.tobytes())
                total += 1
            print(f"{label}/{group}: {len(photos)} photos")
    print(f"Imported {total} photos into {dst}")


if __name__ == "__main__":
    main()
