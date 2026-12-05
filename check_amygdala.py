"""Audit one existing validation case. Place beside run_robustness.py."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torchio as tio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import run_robustness as rb


def geometry(img):
    return (img.GetSize(), img.GetSpacing(), img.GetOrigin(), img.GetDirection())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--subject', default='100307')
    args = parser.parse_args()
    run = args.run.resolve()
    protocol = json.loads((run / 'protocol.json').read_text(encoding='utf-8'))
    if args.subject not in protocol['validation_subjects']:
        raise ValueError('Use a validation subject from the saved protocol.')
    root = Path(rb.__file__).resolve().parent
    for name, expected in protocol['source_hashes'].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Source changed since training: ' + name)
    out = run / ('audit_' + args.subject)
    out.mkdir(exist_ok=False)  # Preserve any previous audit.
    print('Loading saved models. No training.', flush=True)
    bundle = joblib.load(run / 'models.joblib')
    data = Path(protocol['data_root'])
    rb.pu.load_atlas_images(str(data / 'atlas'))
    paths = rb.crawl(str(data / 'train'))[args.subject]
    print('Processing original image:', args.subject, flush=True)
    clean = rb.pu.pre_process(args.subject, dict(paths), **dict(rb.params(), training=False))
    rb.check_features(clean, bundle['feature_names'])
    sigma, seed = 0.2, 42
    actual_seed = int.from_bytes(hashlib.sha256(f'{args.subject}:{seed}'.encode()).digest()[:4], 'little')
    print('Processing noisy image: sigma=0.2, seed=42', flush=True)
    noisy = rb.noisy_image(clean, sigma, actual_seed)
    rb.check_features(noisy, bundle['feature_names'])
    B = rb.B
    mask_img = clean.images[B.BrainMask]
    mask = sitk.GetArrayFromImage(mask_img) > 0
    gt_img = rb.pu.mask_with_brain(clean.images[B.GroundTruth], mask_img)
    truth = sitk.GetArrayFromImage(gt_img)
    checks = {
        'geometry_unchanged': all(geometry(clean.images[k]) == geometry(noisy.images[k]) for k in [B.T1w, B.T2w]),
        'labels_unchanged': np.array_equal(sitk.GetArrayFromImage(clean.images[B.GroundTruth]), sitk.GetArrayFromImage(noisy.images[B.GroundTruth])),
        'mask_unchanged': np.array_equal(mask, sitk.GetArrayFromImage(noisy.images[B.BrainMask]) > 0),
        'voxel_order_unchanged': np.array_equal(clean.feature_voxels, noisy.feature_voxels),
        'coordinates_unchanged': np.array_equal(clean.feature_matrix[0][:, :3], noisy.feature_matrix[0][:, :3]),
    }
    # Repeat the exact noise draw without the expensive radiomics extraction.
    subject = tio.Subject(t1=tio.ScalarImage.from_sitk(clean.images[B.T1w]),
                          t2=tio.ScalarImage.from_sitk(clean.images[B.T2w]))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(actual_seed)
        repeated = tio.RandomNoise(mean=0, std=(sigma, sigma))(subject)
    noise_stats = {}
    for key, name in [(B.T1w, 't1'), (B.T2w, 't2')]:
        original = sitk.GetArrayFromImage(clean.images[key])
        changed = sitk.GetArrayFromImage(noisy.images[key])
        repeat = sitk.GetArrayFromImage(rb.pu.mask_with_brain(repeated[name].as_sitk(), mask_img))
        delta = (changed - original)[mask]
        checks[name + '_repeat_identical'] = np.array_equal(changed, repeat)
        checks[name + '_background_zero'] = bool(np.all(changed[~mask] == 0))
        noise_stats[name] = {'mean': float(delta.mean()), 'std': float(delta.std()), 'requested_std': sigma}
    sitk.WriteImage(gt_img, str(out / 'ground_truth.mha'), True)
    results, binary_rows, views = [], [], {}
    for condition, img, noise_sd, noise_seed in [('clean', clean, 0., -1), ('noise', noisy, sigma, seed)]:
        print('Predicting all models:', condition, flush=True)
        sitk.WriteImage(img.images[B.T1w], str(out / (condition + '_T1.mha')), True)
        sitk.WriteImage(img.images[B.T2w], str(out / (condition + '_T2.mha')), True)
        views[condition] = {'T1': sitk.GetArrayFromImage(img.images[B.T1w])}
        for model_name, model in bundle['models'].items():
            x = img.feature_matrix[0]
            pred = np.empty(len(x), dtype=np.uint8)
            for start in range(0, len(x), 100000):
                pred[start:start+100000] = model.predict(x[start:start+100000])
            seg = rb.pu.rows_to_image(pred, img.feature_voxels, img.image_properties, background=0)
            seg = rb.pu.mask_with_brain(seg, mask_img)
            sitk.WriteImage(seg, str(out / f'{condition}_{model_name}_SEG.mha'), True)
            arr = sitk.GetArrayFromImage(seg)
            views[condition][model_name] = arr == 4
            target, predicted = truth == 4, arr == 4
            tp = int(np.count_nonzero(target & predicted))
            ng, npred = int(target.sum()), int(predicted.sum())
            voxel_mm3 = float(np.prod(seg.GetSpacing()))
            binary_rows.append(dict(CONDITION=condition, MODEL=model_name, GT_VOXELS=ng,
                PRED_VOXELS=npred, GT_VOLUME_MM3=ng*voxel_mm3, PRED_VOLUME_MM3=npred*voxel_mm3,
                TRUE_POSITIVES=tp, FALSE_POSITIVES=npred-tp, FALSE_NEGATIVES=ng-tp,
                PRECISION=tp/npred if npred else np.nan, RECALL=tp/ng if ng else np.nan,
                DICE=2*tp/(ng+npred) if ng+npred else np.nan))
            evaluator = rb.pu.init_evaluator()
            evaluator.evaluate(seg, gt_img, args.subject)
            table = rb.results_table(evaluator.results)
            table['MODEL'], table['SIGMA'], table['SEED'] = model_name, noise_sd, noise_seed
            results.append(table)
    fresh = pd.concat(results, ignore_index=True)
    fresh['SUBJECT'] = fresh.SUBJECT.astype(str)
    previous = pd.read_csv(run / 'scores_all.csv', dtype={'SUBJECT': str})
    keys = ['SUBJECT', 'MODEL', 'LABEL', 'METRIC', 'SIGMA', 'SEED']
    paired = fresh.merge(previous, on=keys, suffixes=('_AUDIT', '_SAVED'), validate='one_to_one')
    paired['ABS_DIFFERENCE'] = abs(paired.VALUE_AUDIT - paired.VALUE_SAVED)
    checks['all_60_metrics_matched'] = len(paired) == len(fresh) == 60
    checks['saved_metrics_reproduced'] = bool(len(paired) == 60 and np.allclose(paired.VALUE_AUDIT, paired.VALUE_SAVED, atol=1e-6, rtol=0))
    binary = pd.DataFrame(binary_rows)
    independent = binary.merge(fresh[(fresh.LABEL == 'Amygdala') & (fresh.METRIC == 'DICE')].assign(CONDITION=lambda d: np.where(d.SIGMA == 0, 'clean', 'noise')), on=['MODEL', 'CONDITION'])
    checks['independent_dice_matches'] = bool(len(independent) == 6 and np.allclose(independent.DICE, independent.VALUE, atol=1e-10, rtol=0))
    binary.to_csv(out / 'amygdala_metrics.csv', index=False)
    paired.to_csv(out / 'reproduction_check.csv', index=False)
    # Three atlas-grid slices selected solely from ground truth, not the predictions.
    counts = (truth == 4).sum(axis=(1, 2))
    if not counts.sum():
        raise ValueError('Ground truth has no amygdala voxels.')
    zs = np.unique(np.searchsorted(np.cumsum(counts), counts.sum()*np.array([.25,.5,.75])))
    models = list(bundle['models'])
    for z in zs:
        fig, axes = plt.subplots(2, 4, figsize=(15, 8))
        for row, condition in enumerate(['clean', 'noise']):
            for col, name in enumerate(['Ground truth'] + models):
                ax = axes[row, col]
                ax.imshow(views[condition]['T1'][z], cmap='gray', vmin=-2, vmax=2, origin='lower')
                target_slice = truth[z] == 4
                if target_slice.any():
                    ax.contour(target_slice, levels=[.5], colors=['#5cff47'], linewidths=1)
                if col:
                    pred_slice = views[condition][name][z]
                    if pred_slice.any():
                        ax.contour(pred_slice, levels=[.5], colors=['#ff40dd'], linewidths=1)
                ax.set_title(condition + '\n' + name, fontsize=11)
                ax.axis('off')
        fig.suptitle(f'{args.subject}: atlas-grid slice z={z}, noise sigma=0.2, seed=42\nDisplay uses NumPy axes; not a clinical orientation display.', fontsize=14)
        fig.legend(handles=[Line2D([0],[0],color='#5cff47',label='Ground truth'), Line2D([0],[0],color='#ff40dd',label='Prediction')], loc='lower center', ncol=2)
        fig.tight_layout(rect=[0,.04,1,.91])
        fig.savefig(out / f'amygdala_slice_{z}.png', dpi=150)
        plt.close(fig)
    report = {'subject': args.subject, 'sigma': sigma, 'seed': seed, 'actual_torch_seed': actual_seed,
              'checks': {k: bool(v) for k,v in checks.items()}, 'noise_statistics': noise_stats,
              'all_checks_passed': all(checks.values()), 'visual_inspection': 'Pending human review of PNG and MHA outputs'}
    (out / 'audit_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(binary.to_string(index=False), flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print('AUDIT SAVED:', out, flush=True)
    if not all(checks.values()):
        raise RuntimeError('At least one check differs. Inspect audit_report.json; do not change the original results.')


if __name__ == '__main__':
    main()
