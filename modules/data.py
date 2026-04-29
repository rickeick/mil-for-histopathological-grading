import os
import cv2
import torch
import numpy as np
from PIL import Image
from collections import Counter
from torchvision import transforms as T
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split

class HistDataset(Dataset):
    def __init__(self, x: list[str], y: list[int], transform: T.Compose, grid: tuple|None, aug_dir: str|None):
        self.x = x
        self.y = y
        self.grid = grid
        self.transform = transform
        if aug_dir: self._add_aug(aug_dir)

    def get_sampler(self):
        class_freq = tuple(Counter(sorted(self.y)).values())
        weights = 1.0 / np.array(class_freq)
        samples_weight = [weights[l] for l in self.y]
        return WeightedRandomSampler(
            samples_weight,
            len(samples_weight),
            replacement=True
        )

    def get_weights(self):
        class_freq = tuple(Counter(sorted(self.y)).values())
        class_freq = torch.tensor(class_freq, dtype=torch.float32)
        effective_num = 1.0 - torch.pow(0.99, class_freq)
        weight = (1.0 - 0.99) / effective_num
        return weight

    def _add_aug(self, aug: str):
        for path, label in zip(self.x.copy(), self.y.copy()):
            name_file = os.path.basename(path)
            path_root = os.path.dirname(path)
            path_root = path_root.replace(aug, f'{aug}-AUG')
            aug_root = os.path.join(path_root, name_file)
            aug_root = os.path.splitext(aug_root)[0]
            if not os.path.isdir(aug_root):
                raise NotADirectoryError(aug_root)
            for item in os.listdir(aug_root):
                path_file = os.path.join(aug_root, item)
                if path_file.endswith(('.jpeg', '.jpg', '.png')):
                    self.x.append(path_file)
                    self.y.append(label)

    def _get_patches(self, img: Image.Image, grid: tuple[int,int]):
        n, m = grid
        W, H = img.size
        patch_w = W // m
        patch_h = H // n
        patches = list()
        for i in range(n):
            for j in range(m):
                left = j * patch_w
                upper = i * patch_h
                right = (j + 1) * patch_w if j < m - 1 else W
                lower = (i + 1) * patch_h if i < n - 1 else H
                patches.append(img.crop((left, upper, right, lower)))
        return patches

    def __getitem__(self, index: int):
        img_path, y = self.x[index], self.y[index]
        x = Image.open(img_path).convert('RGB')
        if self.grid:
            x = self._get_patches(x, self.grid)
            x = [self.transform(p) for p in x]
            x = torch.stack(x, dim=0)
        else:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.x)


class HistTransforms:
    def __init__(self, size: int, norm: bool, extra: bool, clahe: bool):
        self.size = size
        self.norm = norm
        self.extra = extra
        self.clahe = clahe
        self.train_aug = [
            T.RandomVerticalFlip(p=0.5),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(90),
        ]
        self.aug_extra = [
            T.ColorJitter(brightness=0.1, contrast=0.1),
            T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        ]

    def __getitem__(self, phase: str) -> T.Compose:
        transforms = []
        if phase not in ('Train', 'Test', 'Val'):
            raise IndexError('phase not in (Train, Test, Val)')
        if self.clahe:
            transforms.append(T.Lambda(self._apply_clahe))
        if self.size:
            transforms.append(T.Resize((self.size, self.size)))
        if phase == 'Train':
            transforms.extend(self.train_aug)
        if self.extra:
            transforms.extend(self.aug_extra)
        transforms.append(T.ToTensor())
        if self.norm:
            transforms.append(T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
        return T.Compose(transforms)

    def _apply_clahe(self, img: Image.Image) -> Image.Image:
        img_np = np.array(img)
        img_yuv = cv2.cvtColor(img_np, cv2.COLOR_RGB2YUV)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_yuv[:, :, 0] = clahe.apply(img_yuv[:, :, 0])
        img_output = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
        return T.ToPILImage()(img_output)


class Iterator:
    def __init__(self, loader: DataLoader):
        self.iter = iter(loader)
        self.loader = loader

    def __next__(self):
        try: data = next(self.iter)
        except StopIteration:
            self.iter = iter(self.loader)
            data = next(self.iter)
        return data

    def __len__(self):
        return len(self.loader)


def get_domain(
        task: int,
        name: str,
        mag: str|None,
        sub: str|None
    ) -> tuple[list[str],list[int],list[str]]:
    SUB_DIRS: dict[int,tuple[str]] = {
        2: (
            os.path.join('normal'),
            os.path.join('cancer', '{sub}')
        ),
        3: (
            os.path.join('cancer', '{sub}', 'bd'),
            os.path.join('cancer', '{sub}', 'md'),
            os.path.join('cancer', '{sub}', 'pd')
        ),
        4: (
            os.path.join('normal'),
            os.path.join('cancer', '{sub}', 'bd'),
            os.path.join('cancer', '{sub}', 'md'),
            os.path.join('cancer', '{sub}', 'pd')
        )
    }
    CLASS_NAMES = {
        2: ['NORMAL', 'CANCER'],
        3: ['BD', 'MD', 'PD'],
        4: ['NM', 'BD', 'MD', 'PD']
    }
    mag = mag or ''; sub = sub or ''
    x: list[str] = list(); y: list[int] = list()
    base = os.path.dirname(os.path.dirname(__file__))
    base = os.path.join(base, 'datasets', name, mag)
    for label, sub_path in enumerate(SUB_DIRS[task]):
        sub_path = sub_path.format(sub=sub)
        path = os.path.join(base, sub_path)
        if not os.path.isdir(path):
            raise NotADirectoryError(path)
        for root, _, files in os.walk(path):
            for file in files:
                if file.endswith(('png', 'jpg', 'jpeg')):
                    x.append(os.path.join(root, file))
                    y.append(label)
    return x, y, CLASS_NAMES[task]


def cross_val(
        x: list[str],
        y: list[int],
        fold: tuple[list],
        val_size: int|float
    ) -> dict[str,tuple]:
    splits = dict()
    temp_idxs, test_idxs = fold
    x_test, y_test = [x[i] for i in test_idxs], [y[i] for i in test_idxs]
    x_train, y_train = [x[i] for i in temp_idxs], [y[i] for i in temp_idxs]
    if val_size is not None and val_size != 0:
        x_train, x_val, y_train, y_val = train_test_split(
            x_train, y_train, test_size=val_size, stratify=y_train, random_state=42
        )
        splits['Val'] = (x_val, y_val)
    splits['Train'] = (x_train, y_train)
    splits['Test'] = (x_test, y_test)
    return splits


def hold_out(
        x: list[str],
        y: list[int],
        test_size: int|float,
        val_size: int|float
    ) -> dict[str,tuple]:
    splits = dict()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=42
    )
    if val_size is not None and val_size != 0:
        x_train, x_val, y_train, y_val = train_test_split(
            x_train, y_train, test_size=val_size, stratify=y_train, random_state=42
        )
        splits['Val'] = (x_val, y_val)
    splits['Train'] = (x_train, y_train)
    splits['Test'] = (x_test, y_test)
    return splits


def get_datasets(
        splits: dict[str,tuple],
        transforms: HistTransforms,
        aug_dir: str|None,
        grid: tuple|None
    ) -> dict[str,HistDataset]:
    datasets = dict()
    for split in tuple(splits.keys()):
        x, y = splits.pop(split)
        datasets[split] = HistDataset(
            x, y, transforms[split], grid, aug_dir if split == 'Train' else None
        )
    return datasets


def get_loaders(
        datasets: dict[str,HistDataset],
        batch_size: int,
        use_sampler: bool
    ) -> dict[str,DataLoader]:
    loaders = dict()
    for split in tuple(datasets.keys()):
        dataset = datasets.pop(split)
        is_train = (split == 'Train')
        sampler = dataset.get_sampler() if use_sampler and is_train else None
        shuffle = True if (not use_sampler) and is_train else None
        loaders[split] = DataLoader(
            dataset, sampler=sampler,
            num_workers=os.cpu_count()//2,
            batch_size=batch_size,
            pin_memory=is_train,
            shuffle=shuffle,
        )
    return loaders
