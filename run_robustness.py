"""Luisa MIALab: frozen-model, post-normalization Gaussian-noise experiment.

Place beside pipeline.py. Only data/train is opened; five validation subjects
are excluded from training. Run again with the same arguments to resume.
Noise affects T1/T2 inside the brain, after preprocessing, before extraction.
This is a controlled feature/classifier stress test, not acquisition realism
or a test of registration robustness. No retraining on perturbed images.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torchio as tio

from pipeline import crawl, results_table
from mialab.data.structure import BrainImageTypes as B
from mialab.filtering import feature_extraction as features
from mialab.utilities import pipeline_utilities as pu
from mialab.utilities import feature_selection as fs

VALIDATION = ['100307', '100408', '105014', '113619', '114419']


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def params():
    return dict(skullstrip_pre=True, normalization_pre=True,
                registration_pre=True, use_torchio=True,
                coordinates_feature=True, intensity_feature=True,
                gradient_intensity_feature=True, radiomics_feature=True,
                radiomics_features=dict(features.DEFAULT_RADIOMICS_FEATURES),
                radiomics_settings=dict(features.DEFAULT_RADIOMICS_SETTINGS),
                feature_cache_dir=None)


def check_features(img, names=None):
    x, _ = img.feature_matrix
    if names is not None and list(img.feature_names) != list(names):
        raise ValueError('Feature names/order differ from training.')
    if x.shape[1] != 21 or not np.isfinite(x).all():
        raise ValueError('Expected 21 finite features; inspect branch/configuration.')


def noisy_image(clean, sigma, seed):
    """Independent T1/T2 draws; same perturbed images for every model."""
    img = copy.copy(clean)
    img.images = dict(clean.images)
    img.feature_images = {}
    img.feature_matrix = None
    subject = tio.Subject(t1=tio.ScalarImage.from_sitk(clean.images[B.T1w]),
                          t2=tio.ScalarImage.from_sitk(clean.images[B.T2w]))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        perturbed = tio.RandomNoise(mean=0, std=(sigma, sigma))(subject)
    mask = clean.images[B.BrainMask]
    for key, name in [(B.T1w, 't1'), (B.T2w, 't2')]:
        img.images[key] = pu.mask_with_brain(perturbed[name].as_sitk(), mask)
    # No normalization here: otherwise we would alter the noise intervention.
    pu.FeatureExtractor(img, **dict(params(), training=False)).execute()
    img.feature_images = {}
    return img


def train(subjects, out):
    np.random.seed(42)
    matrices, labels, names = [], [], None
    for sid, paths in sorted(subjects.items()):
        print('TRAIN features:', sid, flush=True)
        img = pu.pre_process(sid, dict(paths), **dict(params(), training=True))
        check_features(img, names)
        names = list(img.feature_names)
        matrices.append(img.feature_matrix[0])
        labels.append(img.feature_matrix[1].ravel())
        del img
    x, y = np.concatenate(matrices), np.concatenate(labels)
    del matrices, labels
    if not np.array_equal(np.unique(y), np.arange(6)):
        raise ValueError('Expected all six training classes, including background.')
    print('Training matrix:', x.shape, flush=True)
    multi = fs.make_forest().fit(x, y)
    print('SHAP (training only)', flush=True)
    shap = fs.shap_importance(multi, x, y, names, n_per_class=500)
    shap.to_csv(out / 'shap_importance.csv')
    print('Boruta: seeds 42, 7, 21 (training only)', flush=True)
    rates, selected = fs.boruta_selection(x, y, names, seeds=(42, 7, 21), n_per_class=500)
    rates.to_csv(out / 'boruta_confirmation_rates.csv')
    write_json(out / 'selected_features.json', selected)
    all_model = fs.OneVsRestForests(names).fit(x, y)
    selected_model = fs.OneVsRestForests(names, selected).fit(x, y)
    # Make unchanged classifiers exactly identical in both arms.
    for cls in all_model.classes_:
        if np.array_equal(all_model.columns[cls], selected_model.columns[cls]):
            selected_model.forests[cls] = all_model.forests[cls]
    effective = {str(cls): [names[i] for i in cols]
                 for cls, cols in selected_model.columns.items()}
    write_json(out / 'effective_selected_features.json', effective)
    models = dict(multiclass_all=multi, ovr_all=all_model, ovr_selected=selected_model)
    bundle = dict(models=models, feature_names=names)
    tmp = out / 'models.tmp'
    joblib.dump(bundle, tmp, compress=3)
    tmp.replace(out / 'models.joblib')
    return bundle


def evaluate(img, bundle, sigma, seed):
    check_features(img, bundle['feature_names'])
    x = img.feature_matrix[0]
    mask = img.images[B.BrainMask]
    truth = pu.mask_with_brain(img.images[B.GroundTruth], mask)
    tables = []
    for name, model in bundle['models'].items():
        pred = np.empty(x.shape[0], dtype=np.uint8)
        for start in range(0, len(pred), 100000):
            pred[start:start + 100000] = model.predict(x[start:start + 100000])
        seg = pu.rows_to_image(pred, img.feature_voxels, img.image_properties, background=0)
        evaluator = pu.init_evaluator()
        evaluator.evaluate(pu.mask_with_brain(seg, mask), truth, img.id_)
        table = results_table(evaluator.results)
        table['MODEL'], table['SIGMA'], table['SEED'] = name, sigma, seed
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def summarize(out):
    files = sorted((out / 'scores').glob('*.csv'))
    if not files:
        return
    scores = pd.concat([pd.read_csv(p, dtype={'SUBJECT': str}) for p in files], ignore_index=True)
    scores.to_csv(out / 'scores_all.csv', index=False)
    keys = ['SUBJECT', 'MODEL', 'LABEL', 'METRIC']
    clean = scores[scores.SIGMA == 0][keys + ['VALUE']].rename(columns={'VALUE': 'CLEAN_VALUE'})
    paired = scores[scores.SIGMA > 0].merge(clean, on=keys, validate='many_to_one')
    paired['DELTA_NOISY_MINUS_CLEAN'] = paired.VALUE - paired.CLEAN_VALUE
    paired.to_csv(out / 'paired_noise_changes.csv', index=False)
    # Average repetitions within subject first; seeds are not extra subjects.
    subject = scores.groupby(keys + ['SIGMA'], as_index=False).VALUE.mean()
    subject.to_csv(out / 'subject_means.csv', index=False)
    summary = subject.groupby(['MODEL', 'LABEL', 'METRIC', 'SIGMA']).VALUE.agg(['mean', 'std', 'count'])
    summary.to_csv(out / 'summary.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=['train', 'evaluate', 'all'], default='all')
    parser.add_argument('--sigmas', type=float, nargs='+', default=[0.1, 0.2])
    parser.add_argument('--noise-seeds', type=int, nargs='+', default=[42, 7, 21])
    args = parser.parse_args()
    if any(not np.isfinite(s) or s <= 0 for s in args.sigmas):
        parser.error('Noise sigmas must be finite and positive.')
    if len(set(args.sigmas)) != len(args.sigmas) or len(set(args.noise_seeds)) != len(args.noise_seeds):
        parser.error('Duplicate sigma/seed values are not allowed.')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'scores').mkdir(exist_ok=True)
    subjects = crawl(str(args.data_root / 'train'))
    if any(s not in subjects for s in VALIDATION):
        raise ValueError('The five validation IDs must exist in data-root/train.')
    held_out = {s: subjects.pop(s) for s in VALIDATION}
    if len(subjects) != 15:
        raise ValueError('Expected 15 training subjects after excluding five validation subjects.')
    root = Path(__file__).resolve().parent
    source_paths = [Path(__file__).resolve(), root / 'pipeline.py'] + sorted((root / 'mialab').rglob('*.py'))
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    config = dict(protocol='post-normalization Gaussian noise; both contrasts; mask fixed; no retraining',
                  data_root=str(args.data_root.resolve()), train_subjects=sorted(subjects),
                  validation_subjects=VALIDATION, sigmas=args.sigmas, noise_seeds=args.noise_seeds,
                  boruta_seeds=[42, 7, 21], n_per_class=500, preprocessing=params(),
                  source_hashes=hashes, forest_params=fs.make_forest().get_params(),
                  ovr_class_weight='balanced', empty_selection_fallback='all features',
                  torchio_version=tio.__version__)
    config_path = out / 'protocol.json'
    if config_path.exists():
        if json.loads(config_path.read_text(encoding='utf-8')) != config:
            raise ValueError('Configuration/source changed. Use a NEW output directory.')
    else:
        write_json(config_path, config)
    pu.load_atlas_images(str(args.data_root / 'atlas'))
    model_path = out / 'models.joblib'
    if model_path.exists():
        print('Loading saved frozen models.', flush=True)
        bundle = joblib.load(model_path)
    elif args.stage == 'evaluate':
        raise ValueError('No models.joblib found; run --stage train first.')
    else:
        bundle = train(subjects, out)
    if args.stage == 'train':
        print('TRAINING COMPLETE. Models saved:', model_path, flush=True)
        return
    conditions = [(0.0, -1)] + [(s, seed) for s in args.sigmas for seed in args.noise_seeds]
    for sid, paths in held_out.items():
        pending = [(s, seed) for s, seed in conditions
                   if not (out / 'scores' / f'{sid}_sigma{s:g}_seed{seed}.csv').exists()]
        if not pending:
            continue
        print('VALIDATION preprocessing:', sid, flush=True)
        clean = pu.pre_process(sid, dict(paths), **dict(params(), training=False))
        for sigma, seed in pending:
            print('EVALUATION:', sid, 'sigma=', sigma, 'seed=', seed, flush=True)
            actual_seed = int.from_bytes(hashlib.sha256(f'{sid}:{seed}'.encode()).digest()[:4], 'little')
            img = clean if sigma == 0 else noisy_image(clean, sigma, actual_seed)
            scores = evaluate(img, bundle, sigma, seed)
            target = out / 'scores' / f'{sid}_sigma{sigma:g}_seed{seed}.csv'
            tmp = target.with_suffix('.tmp')
            scores.to_csv(tmp, index=False)
            tmp.replace(target)
            if sigma > 0:
                del img
            summarize(out)
        del clean
    write_json(out / 'COMPLETE.json', {'subjects': len(held_out), 'conditions_per_subject': len(conditions)})
    print('COMPLETE:', out, flush=True)


if __name__ == '__main__':
    main()
