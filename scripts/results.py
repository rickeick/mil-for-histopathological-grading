import os
import re
import json
import shutil
import argparse
import statistics

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('study_name', type=str)
    args = parser.parse_args()
    study_name = args.study_name

    base = os.path.dirname(os.path.dirname(__file__))
    study_path = os.path.join(base, 'saves', study_name)
    output_root = os.path.join(base, 'results', study_name)

    for item in os.listdir(study_path): # exps
        exp_path = os.path.join(study_path, item)
        if not os.path.isdir(exp_path): continue

        pattern = re.compile(r'.+_\d+$')
        metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1-score': []}
        run_dirs = [
            entry.name for entry in os.scandir(exp_path)
            if entry.is_dir() and pattern.match(entry.name)
        ]
        output_exp = os.path.join(output_root, item)
        os.makedirs(output_exp, exist_ok=True)

        for run_dir in run_dirs: # runs
            reports_dir = os.path.join(exp_path, run_dir, 'reports')

            with open(os.path.join(reports_dir, f'test.json')) as f:
                report = json.load(f)
            metrics['accuracy'].append(report['accuracy'])
            for metric in ('precision', 'recall', 'f1-score'):
                metrics[metric].append(report[f'weighted avg'][metric]) #!

            src = os.path.join(reports_dir, f'test-cm.png')
            dst = os.path.join(output_exp, f'{run_dir}.png')
            shutil.copy(src, dst)

        with open(os.path.join(output_root, f'weighted.txt'), 'a') as f:
            f.write(f'{item}\n')
            for metric in metrics:
                mean = f'{statistics.mean(metrics[metric])*100:.2f}%'
                std = f'{statistics.stdev(metrics[metric])*100:.2f}%'
                f.write(f'{metric}: {mean} ± {std}\n')
            f.write('\n')
