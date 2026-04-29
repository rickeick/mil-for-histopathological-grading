import os
import json
import torch
import random
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt
import sklearn.metrics as metrics

class Study:
    def __init__(self, study_file: str, seed: int|None):
        if not os.path.isfile(study_file):
            raise FileNotFoundError(f'Study file not found: {study_file}')
        with open(study_file, 'r') as file:
            configs: dict[str,dict] = json.load(file)
        if not isinstance(configs, dict):
            raise ValueError('Config file must be a JSON object (dict)')
        if 'base' not in configs:
            raise KeyError('Config file must contain a "base" section')
        if not all(isinstance(v, dict) for v in configs.values()):
            raise ValueError('All sections in config file must be dict')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.name = os.path.splitext(os.path.basename(study_file))[0]
        self.exps = {k:v for k,v in configs.items() if k != 'base'}
        self.keys = list(self.exps.keys())
        self.base = configs['base']
        self._set_seed(seed)

    def _set_seed(self, seed: int|None) -> None:
        deterministic = seed is not None
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
        if deterministic:
            os.environ['PYTHONHASHSEED'] = str(seed)
            torch.cuda.manual_seed_all(seed)
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

    def __getitem__(self, idx: int) -> dict:
        exp_name = self.keys[idx]
        return {
            'name': exp_name, **self.base, **self.exps[exp_name],
        }

    def __len__(self) -> int:
        return len(self.keys)


class Manager:
    def __init__(self, *dirs: str, width: int):
        base = os.path.dirname(os.path.dirname(__file__))
        self.root = os.path.join(base, 'saves', *dirs)
        self.w = width

    def set_run(self, run: str):
        self.run = os.path.join(self.root, run)
        self.models = os.path.join(self.run, 'models')
        self.reports = os.path.join(self.run, 'reports')
        if not os.path.exists(self.run):
            os.makedirs(self.models, exist_ok=True)
            os.makedirs(self.reports, exist_ok=True)

    def save_state(self, module: nn.Module, name: str) -> None:
        torch.save(module.state_dict(), os.path.join(self.models, f'{name}.pt'))

    def load_state(self, module: nn.Module, name: str) -> nn.Module:
        file = os.path.join(self.models, f'{name}.pt')
        if os.path.exists(file):
            try:
                state = torch.load(file, weights_only=True)
                module.load_state_dict(state)
            except Exception as e: print(e)
        return module

    def save_checkpoint(self, checkpoint: dict) -> None:
        with open(os.path.join(self.root, 'checkpoint.json'), 'w') as file:
            json.dump(checkpoint, file, ensure_ascii=False, indent=4)

    def load_checkpoint(self) -> dict:
        output = dict()
        path = os.path.join(self.root, 'checkpoint.json')
        if os.path.exists(path):
            with open(path, 'r') as file:
                output = json.load(file)
        return output

    def compute_report(self, y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
        labels = list(range(len(class_names)))
        report = metrics.classification_report(
            y_true, y_pred,
            target_names=class_names, labels=labels,
            zero_division=0.0, output_dict=True
        )
        report['accuracy'] = metrics.accuracy_score(y_true, y_pred)
        report['matrix'] = metrics.confusion_matrix(y_true, y_pred, labels=labels).tolist()
        return report

    def format_report(self, report: dict) -> str:
        lines = list()
        percentage = lambda v: f'{v*100:.1f}%'
        acc = percentage(report.get('accuracy', 0))
        lines.append(f'accuracy: {acc}'.center(self.w))
        lines.append((' '*14 + 'precision  recall  f1-score  support').center(self.w))
        for k, v in report.items():
            if isinstance(v, dict):
                sp = int(v.get('support', 0))
                rc = percentage(v.get('recall', 0))
                f1 = percentage(v.get('f1-score', 0))
                pc = percentage(v.get('precision', 0))
                line = f'{k:<12}  {pc:>9}  {rc:>6}  {f1:>8}  {sp:>7}'
                lines.append(line.center(self.w))
        return '\n'.join(lines)

    def save_report(self, report: dict, name: str) -> None:
        if 'matrix' in report:
            cm = np.array(report['matrix'])
            metrics.ConfusionMatrixDisplay(cm).plot(cmap='Blues')
            plt.title('Matriz de Confusão')
            plt.savefig(os.path.join(self.reports, f'{name}-cm.png'))
            plt.close()
        with open(os.path.join(self.reports, f'{name}.json'), 'w') as file:
            json.dump(report, file, ensure_ascii=False, indent=4)

    def log(self, obj: dict|str, fill: str=' ') -> None:
        if isinstance(obj, dict): entry = self.format_report(obj)+'\n'
        elif isinstance(obj, str): entry = obj.center(self.w, fill)+'\n'
        else: raise ValueError(f'expected str or dict, but got {type(obj)}')
        with open(os.path.join(self.run, 'train.log'), 'a+') as file:
            file.write(entry+'\n')
        print(entry)
