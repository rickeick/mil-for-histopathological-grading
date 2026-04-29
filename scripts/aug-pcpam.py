import os, os.path as osp
import cv2, albumentations as A

def base_transform():
    return A.Compose([
        A.Rotate(
            limit=180,
            border_mode=0,
            p=0.7
        ),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=(0.7, 1.3),
            contrast_limit=(0.7, 1.3),
            p=0.3
        ),
        A.GaussNoise(
            std_range=(0.003, 0.01),
            p=0.2
        ),
    ])


def aggr_transform():
    return A.Compose([
        A.Rotate(
            limit=180,
            border_mode=0,
            p=0.9
        ),
        A.HorizontalFlip(p=0.7),
        A.VerticalFlip(p=0.7),
        A.RandomBrightnessContrast(
            brightness_limit=(0.7, 1.3),
            contrast_limit=(0.7, 1.3),
            p=0.5
        ),
        A.GaussNoise(
            std_range=(0.01, 0.03),
            p=0.3
        ),
        A.GridDistortion(
            distort_limit=0.2,
            num_steps=4,
            p=0.2
        ),
    ])


BASE = osp.dirname(osp.dirname(__file__))
OUTPUT = osp.join(BASE, 'datasets', 'PCPAm-AUG')
INPUT = osp.join(BASE, 'datasets', 'PCPAm')
VALIDS = ('.png', '.jpg', '.jpeg')

for mag in ('40X', '100X'):
    source_mag = osp.join(INPUT, mag)
    output_mag = osp.join(OUTPUT, mag)

    for dirpath, _, filepath in os.walk(source_mag):
        if dirpath.endswith('bd'):
            transform, num_augs = aggr_transform(), 10
        else:
            transform, num_augs = base_transform(), 5

        rel_path = osp.relpath(dirpath, source_mag)
        images = [f for f in filepath if f.endswith(VALIDS)]

        for img_name in images:
            name, ext = osp.splitext(img_name)
            img_path = osp.join(dirpath, img_name)
            image = cv2.imread(img_path)
            if image is None: continue

            output_dir = osp.join(output_mag, rel_path, name)
            os.makedirs(output_dir, exist_ok=True)

            for i in range(num_augs):
                out_path = osp.join(output_dir, f'aug_{i}{ext}')
                aug_image = transform(image=image)['image']
                cv2.imwrite(out_path, aug_image)
