import torch.cuda as cuda
from torch.optim import Adam
from torch.nn import DataParallel
from argparse import ArgumentParser
from torch.nn import CrossEntropyLoss
from sklearn.model_selection import StratifiedKFold as SKF
from modules import data, net, utils

TASK = 4
SEED = 42

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('study_file', type=str, help='Arquivo de configuração do estudo')
    study_file = parser.parse_args().study_file
    study = utils.Study(study_file, seed=SEED)
    model_confs = {
        'heads': [TASK],
        'out_features': 256,
        'dropout': 0.25,
        'depth': '201',
    }

    if study.device.type != 'cuda' or cuda.device_count() < 2:
        print('Execução requer ao menos duas GPUs Nvidia'); exit(1)

    for exp in study:
        mag = exp['mag']
        grid = exp['grid']
        size = exp['size']
        norm = exp['norm']
        extra = exp['extra']
        clahe = exp['clahe']
        folds = exp['folds']
        use_sampler = exp['use_sampler']
        aug_dir = 'PCPAm' if exp['use_aug'] else None

        lr = exp['lr']
        bs = exp['bs']
        agg = exp['agg']
        swap = exp['swap']
        epochs = exp['epochs']
        use_focal = exp['use_focal']

        transforms = data.HistTransforms(size, norm, extra, clahe)
        x, y, class_names = data.get_domain(TASK, 'PCPAm', mag, None)
        skf = SKF(n_splits=folds, shuffle=True, random_state=SEED)
        list_folds = list(skf.split(x, y))

        manager = utils.Manager(study.name, exp['name'], width=54)
        checkpoint = manager.load_checkpoint()
        fold = checkpoint.get('fold', 0)
        for f in range(fold, folds):
            manager.set_run(f'fold_{f}')
            splits = data.cross_val(x, y, list_folds[f], val_size=0.2)
            datasets = data.get_datasets(splits, transforms, aug_dir, grid)
            weights = datasets['Train'].get_weights().to(study.device)
            loaders = data.get_loaders(datasets, batch_size=bs, use_sampler=use_sampler)

            if use_focal: weights = weights / weights.sum()
            criterion = net.FocalLoss(weights) if use_focal else CrossEntropyLoss(weights)
            criterion = criterion.to(study.device)

            model = net.HistDenseNet(aggregate=agg, **model_confs)
            model = manager.load_state(model, 'last').to(study.device)
            model = DataParallel(model)

            checkpoint['fold'] = f
            epoch, best = checkpoint.get(f'fold_{f}', [0,0])
            for e in range(epoch, epochs):
                if e == epoch or e == swap:
                    if e < swap:
                        model.module.freeze_backbone_layers()
                        optimizer = Adam(model.module.parameters_unfreeze(), lr=lr)
                    else:
                        model.module.unfreeze_all_layers()
                        optimizer = Adam(model.module.parameters_unfreeze(), lr=lr*0.1)
                score = 0.0

                manager.log(f'Fold: {f+1}/{folds} - Epoch {e+1}/{epochs}', fill='-')
                loss = net.train(model, loaders['Train'], optimizer, criterion, study.device)
                manager.log(f'Loss: {loss:.6f}')

                manager.log('Relatório de Treino')
                true, pred = net.evaluate(model, loaders['Train'], study.device)
                report = manager.compute_report(true, pred, class_names)
                score += report['accuracy']
                manager.log(report)

                manager.log('Relatório de Validação')
                true, pred = net.evaluate(model, loaders['Val'], study.device)
                report = manager.compute_report(true, pred, class_names)
                score += report['accuracy']*10
                manager.log(report)

                if score > best:
                    manager.save_state(model.module, 'best')
                    best = score

                checkpoint[f'fold_{f}'] = [e+1, best]
                manager.save_checkpoint(checkpoint)
                manager.save_state(model.module, 'last')

            manager.log('Teste Final', fill='=')
            model = net.HistDenseNet(aggregate=agg, **model_confs)
            model = manager.load_state(model, 'best').to(study.device)
            true, pred = net.evaluate(model, loaders['Test'], study.device)
            report = manager.compute_report(true, pred, class_names)
            manager.save_report(report, name='test')
            manager.log(report)

        checkpoint['fold'] = folds
        manager.save_checkpoint(checkpoint)
