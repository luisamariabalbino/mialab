"""A medical image analysis pipeline.

Brain tissue segmentation with random forests, plus label-specific feature selection (luisa-branch):

    1. Pre-processing: registration, skull stripping, z-score normalization inside the brain mask (TorchIO)
    2. Features: atlas coordinates, T1/T2 intensity and gradient, T1/T2 Gaussian and LoG filters (1, 2, 4 mm),
       PyRadiomics voxel features for T1 and T2 (first-order; optional GLCM texture on a 2 mm grid)
    3. Training (training subjects of the current split only):
         A  multiclass_all : one multiclass random forest, all features (baseline)
         -  SHAP on model A, per structure
         -  Boruta per structure (structure vs rest), repeated over seeds -> selected feature sets
         B  ovr_all        : one binary forest per class, all features (matched reference)
         C  ovr_selected   : one binary forest per class, each structure uses only its selected features
    4. Evaluation: prediction and ground truth are skull-stripped with the brain mask before Dice and HD95.

Comparing B and C isolates the effect of feature selection (same architecture, only the inputs differ).
Comparing A and B shows the effect of the architecture (multiclass vs one-vs-rest).

Evaluation modes (choose one):
    --cv_folds K               K-fold cross-validation over all training subjects (robustness; recommended)
    --validation_subjects ...  hold out these training subjects and evaluate on them
    (neither)                  train on all training subjects, evaluate on --data_test_dir (final run only)

--repeats R repeats everything with different random seeds (voxel sampling, forests, Boruta).
Paired Wilcoxon signed-rank tests over subjects are written to statistics.csv.

--artifacts noise biasfield blur motion ghosting noise_post adds a TorchIO robustness analysis (first repeat
only): every evaluation subject is also corrupted with each artifact at each --artifact_levels strength (low, high),
--artifact_repetitions times with different random draws. Feature stability (clean vs artifact correlation), the
Dice/HD95/precision/recall/volume of the three models on the corrupted images and the paired changes (corrupted
minus clean) are reported. --save_slices SUBJECT saves slice images of one subject for every condition.

--postprocess also evaluates every model after keeping only the largest connected region(s) per structure
(two for the bilateral hippocampus, amygdala and thalamus). These results are named <model>_pp and compared
with the raw predictions in statistics.csv (e.g. ovr_all_pp vs ovr_all).
"""
import argparse
import datetime
import json
import os
import sys
import timeit

import numpy as np
import pandas as pd
import SimpleITK as sitk

try:
    import mialab.data.structure as structure
    import mialab.filtering.feature_extraction as fltr_feat
    import mialab.filtering.postprocessing as fltr_post
    import mialab.utilities.feature_selection as fsel
    import mialab.utilities.file_access_utilities as futil
    import mialab.utilities.pipeline_utilities as putil
    import mialab.utilities.robustness as robust
except ImportError:
    # Append the MIALab root directory to Python path
    sys.path.insert(0, os.path.join(os.path.dirname(sys.argv[0]), '..'))
    import mialab.data.structure as structure
    import mialab.filtering.feature_extraction as fltr_feat
    import mialab.filtering.postprocessing as fltr_post
    import mialab.utilities.feature_selection as fsel
    import mialab.utilities.file_access_utilities as futil
    import mialab.utilities.pipeline_utilities as putil
    import mialab.utilities.robustness as robust

LOADING_KEYS = [structure.BrainImageTypes.T1w,
                structure.BrainImageTypes.T2w,
                structure.BrainImageTypes.GroundTruth,
                structure.BrainImageTypes.BrainMask,
                structure.BrainImageTypes.RegistrationTransform]  # the list of data we will load

#: Optional PyRadiomics texture features, enabled with --glcm (computed on a coarser grid, see --texture_spacing)
GLCM_FEATURES = {'glcm': ['Contrast', 'Correlation', 'JointEntropy', 'Idm']}

BASE_STRATEGIES = ['multiclass_all', 'ovr_all', 'ovr_selected']
#: Post-processed versions (largest connected regions, see --postprocess) are named <strategy>_pp
PP_SUFFIX = '_pp'
STRATEGIES = BASE_STRATEGIES + [s + PP_SUFFIX for s in BASE_STRATEGIES]
#: Metrics where higher is better / lower is better (volumes are descriptive and not tested)
HIGHER_IS_BETTER = ('DICE', 'PRECISION', 'RECALL')
TESTED_METRICS = ('DICE', 'HDRFDST95', 'PRECISION', 'RECALL')
LABEL_IDS = {'WhiteMatter': 1, 'GreyMatter': 2, 'Hippocampus': 3, 'Amygdala': 4, 'Thalamus': 5}
#: Pairs compared with the paired Wilcoxon test: (strategy, reference)
COMPARISONS = [('ovr_selected', 'ovr_all'), ('multiclass_all', 'ovr_all')] + \
              [(s + PP_SUFFIX, s) for s in BASE_STRATEGIES] + \
              [('ovr_selected' + PP_SUFFIX, 'ovr_all' + PP_SUFFIX), ('multiclass_all' + PP_SUFFIX, 'ovr_all' + PP_SUFFIX)]


def crawl(directory: str) -> dict:
    """Finds the subjects in a data directory."""
    crawler = futil.FileSystemDataCrawler(directory, LOADING_KEYS, futil.BrainImageFilePathGenerator(),
                                          futil.DataDirectoryFilter())
    return crawler.data


def make_splits(train_data: dict, test_dir: str, cv_folds: int, validation_subjects) -> list:
    """Returns a list of (name, train_ids, eval_data) splits."""
    if cv_folds and cv_folds > 1:
        ids = sorted(train_data)
        if cv_folds > len(ids):
            raise ValueError('More folds ({}) than training subjects ({})'.format(cv_folds, len(ids)))
        order = np.random.default_rng(42).permutation(ids)  # fixed fold assignment
        splits = []
        for k, eval_ids in enumerate(np.array_split(order, cv_folds)):
            eval_ids = sorted(eval_ids.tolist())
            splits.append(('fold{}'.format(k), [i for i in ids if i not in eval_ids],
                           {i: train_data[i] for i in eval_ids}))
        return splits
    if validation_subjects:
        missing = [s for s in validation_subjects if s not in train_data]
        if missing:
            raise ValueError('Validation subjects not found in the training folder: {}'.format(missing))
        return [('validation', [i for i in sorted(train_data) if i not in validation_subjects],
                 {i: train_data[i] for i in validation_subjects})]
    return [('test', sorted(train_data), crawl(test_dir))]


def subject_features(id_: str, paths: dict, params: dict, artifact: str = None, level: str = 'high',
                     repetition: int = 0):
    """Pre-processes one subject and returns its brain-voxel feature rows, labels and the BrainImage."""
    params = dict(params, training=False)
    if artifact:  # never mix artifact features into the cache
        params.update(artifact=artifact, artifact_level=level, artifact_repetition=repetition,
                      feature_cache_dir=None)
    img = putil.pre_process(id_, dict(paths), **params)
    data, labels = img.feature_matrix
    return data, labels.ravel(), img


def paired_statistics(results: pd.DataFrame) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank tests over subjects (values averaged over repeats first)."""
    from scipy import stats

    results = results[results['METRIC'].isin(TESTED_METRICS)]
    per_subject = results.groupby(['METRIC', 'LABEL', 'SUBJECT', 'STRATEGY'])['VALUE'].mean().unstack('STRATEGY')
    rows = []
    for strategy, reference in COMPARISONS:
        if strategy not in per_subject or reference not in per_subject:
            continue
        for (metric_name, label), group in per_subject.groupby(level=[0, 1]):
            diff = (group[strategy] - group[reference]).dropna()
            if diff.empty:
                continue
            higher_better = metric_name in HIGHER_IS_BETTER
            better = (diff > 0).sum() if higher_better else (diff < 0).sum()
            worse = (diff < 0).sum() if higher_better else (diff > 0).sum()
            p_value = np.nan
            if (diff != 0).any() and diff.size >= 2:
                p_value = stats.wilcoxon(diff).pvalue
            rows.append({'COMPARISON': '{} vs {}'.format(strategy, reference), 'METRIC': metric_name,
                         'LABEL': label, 'N_SUBJECTS': diff.size, 'MEAN_DIFF': diff.mean(),
                         'MEDIAN_DIFF': diff.median(), 'N_BETTER': better, 'N_WORSE': worse,
                         'P_WILCOXON': p_value})
    return pd.DataFrame(rows)


def main(result_dir: str, data_atlas_dir: str, data_train_dir: str, data_test_dir: str, radiomics: bool = True,
         glcm: bool = False, texture_spacing: float = 2.0, filters: bool = True, cache_dir: str = None,
         boruta_seeds=(42, 7, 21, 84, 123), n_per_class: int = 500, skip_selection: bool = False,
         validation_subjects=None, cv_folds: int = 0, repeats: int = 1, save_segmentations: bool = True,
         artifacts=None, artifact_levels=('low', 'high'), artifact_repetitions: int = 1, save_slices=None,
         slice_structure: str = 'Amygdala', postprocess: bool = False):
    """Brain tissue segmentation using random forests, with SHAP/Boruta label-specific feature selection."""
    t = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    result_dir = fsel.ensure_dir(os.path.join(result_dir, t))

    putil.load_atlas_images(data_atlas_dir)

    radiomics_features = dict(fltr_feat.DEFAULT_RADIOMICS_FEATURES)
    if glcm:
        radiomics_features.update(GLCM_FEATURES)

    pre_process_params = {'skullstrip_pre': True,
                          'normalization_pre': True,
                          'registration_pre': True,
                          'use_torchio': True,
                          'coordinates_feature': True,
                          'intensity_feature': True,
                          'gradient_intensity_feature': True,
                          'filter_feature': filters,
                          'radiomics_feature': radiomics,
                          'radiomics_features': radiomics_features,
                          'radiomics_settings': dict(fltr_feat.DEFAULT_RADIOMICS_SETTINGS),
                          'texture_spacing': texture_spacing,
                          'feature_cache_dir': cache_dir}

    train_data = crawl(data_train_dir)
    splits = make_splits(train_data, data_test_dir, cv_folds, validation_subjects)
    print('Mode: {} split(s) x {} repeat(s)'.format(len(splits), repeats))
    for name, train_ids, eval_data in splits:
        print(' {:<10} train {:>2} subjects, evaluate {:>2}: {}'.format(name, len(train_ids), len(eval_data),
                                                                       ' '.join(sorted(eval_data))))

    # -------------------------------------------------------------- training voxels of every subject (one pass)
    print('-' * 5, 'Features of the training subjects...')
    needed = sorted(set(i for _, train_ids, _ in splits for i in train_ids))
    samples = {}  # (repeat, subject) -> (data, labels)
    feature_names = None
    for n, id_ in enumerate(needed):
        data, labels, img = subject_features(id_, train_data[id_], pre_process_params)
        feature_names = img.feature_names
        for r in range(repeats):
            rows = putil.sample_training_rows(labels, np.random.default_rng([r, n]))
            samples[(r, id_)] = (data[rows], labels[rows])
        del data, labels, img
    print(' {} features: {}'.format(len(feature_names), ', '.join(feature_names)))

    records = []
    selections = []
    stability_records = []
    artifacts = list(artifacts or [])
    post_processor = fltr_post.LargestComponents() if postprocess else None
    for r in range(repeats):
        seed = 42 + r
        repeat_boruta_seeds = tuple(s + 1000 * r for s in boruta_seeds)
        for split_name, train_ids, eval_data in splits:
            tag = '{}_repeat{}'.format(split_name, r)
            print('=' * 5, tag)
            analysis_dir = fsel.ensure_dir(os.path.join(result_dir, 'feature_analysis', tag))
            data_train = np.concatenate([samples[(r, i)][0] for i in train_ids])
            labels_train = np.concatenate([samples[(r, i)][1] for i in train_ids])
            print(' {} training voxels'.format(data_train.shape[0]))

            models = {'multiclass_all': fsel.make_forest(random_state=seed).fit(data_train, labels_train)}

            shap_table = fsel.shap_importance(models['multiclass_all'], data_train, labels_train, feature_names,
                                              n_per_class=n_per_class, seed=seed)
            shap_table.to_csv(os.path.join(analysis_dir, 'shap_importance.csv'))
            fsel.save_heatmap(shap_table, os.path.join(analysis_dir, 'shap_relative_importance.png'),
                              'Relative SHAP importance ({})'.format(tag), normalize_rows=True)

            if not skip_selection:
                start_time = timeit.default_timer()
                boruta_rates, feature_sets = fsel.boruta_selection(data_train, labels_train, feature_names,
                                                                   seeds=repeat_boruta_seeds,
                                                                   n_per_class=n_per_class)
                print(' Boruta done in {:.0f} s'.format(timeit.default_timer() - start_time))
                boruta_rates.to_csv(os.path.join(analysis_dir, 'boruta_confirmation_rates.csv'))
                fsel.save_heatmap(boruta_rates, os.path.join(analysis_dir, 'boruta_confirmation_rates.png'),
                                  'Boruta confirmation rate ({})'.format(tag))
                fsel.save_feature_sets(feature_sets, feature_names,
                                       os.path.join(analysis_dir, 'selected_features.json'))
                for name, selected in feature_sets.items():
                    note = '' if selected else '  (none confirmed: falls back to all features)'
                    print(' {:<12} keeps {:>3} / {}{}'.format(name, len(selected), len(feature_names), note))
                    selections.append({'REPEAT': r, 'SPLIT': split_name, 'STRUCTURE': name,
                                       **{f: float(f in selected) for f in feature_names}})
                print(' Noise control confirmed in {:.0%} of runs'.format(boruta_rates[fsel.NOISE_FEATURE].mean()))

            models['ovr_all'] = fsel.OneVsRestForests(feature_names, seed=seed).fit(data_train, labels_train)
            if not skip_selection:
                models['ovr_selected'] = fsel.OneVsRestForests(feature_names, feature_sets, seed=seed).fit(
                    data_train, labels_train)
            del data_train, labels_train

            # robustness analysis (first repeat): (artifact, level, repetition); clean images first
            conditions = [('none', 'none', -1)]
            if r == 0:
                conditions += [(a, lv, k) for a in artifacts for lv in artifact_levels
                               for k in range(artifact_repetitions)]
            evaluated = list(models) + ([name + PP_SUFFIX for name in models] if post_processor else [])
            evaluators = {(name, c): putil.init_evaluator() for name in evaluated for c in conditions}
            for id_, paths in eval_data.items():
                data, _, img = subject_features(id_, paths, pre_process_params)
                brain_mask = img.images[structure.BrainImageTypes.BrainMask]
                ground_truth = putil.mask_with_brain(img.images[structure.BrainImageTypes.GroundTruth], brain_mask)
                slices = save_slices is not None and r == 0 and id_ in save_slices
                if slices:
                    gt_array = sitk.GetArrayFromImage(ground_truth)
                    slice_z = robust.slice_with_most(gt_array, LABEL_IDS[slice_structure])
                    slice_dir = fsel.ensure_dir(os.path.join(result_dir, 'slices', id_))
                for condition in conditions:
                    artifact, level, repetition = condition
                    if artifact == 'none':
                        data_eval, img_eval = data, img
                    else:
                        data_eval, _, img_eval = subject_features(id_, paths, pre_process_params, artifact, level,
                                                                  repetition)
                        if not np.array_equal(img_eval.feature_voxels, img.feature_voxels):
                            raise RuntimeError('Brain mask changed with artifact ' + artifact)
                        corr = robust.feature_correlations(data, data_eval, feature_names)
                        for feature, value in corr.items():
                            stability_records.append({'SUBJECT': id_, 'ARTIFACT': artifact, 'LEVEL': level,
                                                      'ART_REPETITION': repetition, 'FEATURE': feature,
                                                      'CORRELATION': value})
                    slice_predictions = {}
                    for name, model in models.items():
                        predictions = model.predict(data_eval).astype(np.uint8)
                        prediction = putil.rows_to_image(predictions, img.feature_voxels, img.image_properties)
                        prediction = putil.mask_with_brain(prediction, brain_mask)
                        evaluators[(name, condition)].evaluate(prediction, ground_truth, id_)
                        if save_segmentations and r == 0 and artifact == 'none':
                            sitk.WriteImage(prediction,
                                            os.path.join(result_dir, '{}_{}_SEG.mha'.format(id_, name)), True)
                        if slices:
                            slice_predictions[name] = sitk.GetArrayFromImage(prediction)
                        if post_processor is not None:
                            cleaned = post_processor.execute(prediction)
                            evaluators[(name + PP_SUFFIX, condition)].evaluate(cleaned, ground_truth, id_)
                            if save_segmentations and r == 0 and artifact == 'none':
                                sitk.WriteImage(cleaned, os.path.join(
                                    result_dir, '{}_{}{}_SEG.mha'.format(id_, name, PP_SUFFIX)), True)
                            if slices:
                                slice_predictions[name + PP_SUFFIX] = sitk.GetArrayFromImage(cleaned)
                    if slices:
                        label = 'clean' if artifact == 'none' else '{}_{}_rep{}'.format(artifact, level, repetition)
                        robust.save_slice_figure(
                            sitk.GetArrayFromImage(img_eval.images[structure.BrainImageTypes.T1w]), gt_array,
                            slice_predictions, LABEL_IDS[slice_structure], slice_structure, slice_z,
                            '{}: {} (slice z={}, T1w as used for the features)'.format(id_, label, slice_z),
                            os.path.join(slice_dir, '{}_{}.png'.format(slice_structure, label)))
                    if artifact != 'none':
                        del data_eval, img_eval
                del data, img

            for (name, (artifact, level, repetition)), evaluator in evaluators.items():
                for res in evaluator.results:
                    records.append({'REPEAT': r, 'SPLIT': split_name, 'STRATEGY': name, 'ARTIFACT': artifact,
                                    'LEVEL': level, 'ART_REPETITION': repetition, 'SUBJECT': res.id_,
                                    'LABEL': res.label, 'METRIC': res.metric, 'VALUE': res.value})

    # --------------------------------------------------------------------------------------------- results
    all_results = pd.DataFrame(records)
    all_results.to_csv(os.path.join(result_dir, 'results_all.csv'), index=False)
    results = all_results[all_results['ARTIFACT'] == 'none'].drop(
        columns=['ARTIFACT', 'LEVEL', 'ART_REPETITION'])  # clean images

    comparison = results.groupby(['METRIC', 'LABEL', 'STRATEGY'])['VALUE'].agg(['mean', 'std']).unstack('STRATEGY')
    comparison = comparison.reindex(columns=[(s, st) for s in ('mean', 'std') for st in STRATEGIES
                                             if (s, st) in comparison.columns])
    comparison.to_csv(os.path.join(result_dir, 'comparison_mean_std.csv'))

    statistics = paired_statistics(results)
    statistics.to_csv(os.path.join(result_dir, 'statistics.csv'), index=False)

    selection_frequency = None
    if selections:
        selection = pd.DataFrame(selections)
        selection_frequency = selection.groupby('STRUCTURE')[feature_names].mean()
        selection_frequency.to_csv(os.path.join(result_dir, 'selection_stability.csv'))
        if len(selection) > len(fsel.LABEL_NAMES):  # more than one split or repeat
            fsel.save_heatmap(selection_frequency, os.path.join(result_dir, 'selection_stability.png'),
                              'Fraction of splits/repeats in which a feature was selected')

    robustness_summary = None
    if artifacts:
        robust_results = all_results[all_results['REPEAT'] == 0]
        robust_results.to_csv(os.path.join(result_dir, 'robustness_results.csv'), index=False)
        robust_results = robust_results.assign(CONDITION=np.where(
            robust_results['ARTIFACT'] == 'none', 'none',
            robust_results['ARTIFACT'] + '_' + robust_results['LEVEL']))
        condition_order = ['none'] + [robust.condition_name(a, lv) for a in artifacts for lv in artifact_levels]
        # mean over subjects (repetitions averaged within each subject first)
        per_subject = robust_results.groupby(['METRIC', 'LABEL', 'CONDITION', 'STRATEGY', 'SUBJECT'])['VALUE'].mean()
        robustness_summary = per_subject.groupby(['METRIC', 'LABEL', 'CONDITION', 'STRATEGY']).mean() \
            .unstack('STRATEGY')
        robustness_summary = robustness_summary[[s for s in STRATEGIES if s in robustness_summary.columns]]
        robustness_summary = robustness_summary.reindex(
            pd.MultiIndex.from_product([robustness_summary.index.levels[0], robustness_summary.index.levels[1],
                                        condition_order], names=robustness_summary.index.names)).dropna(how='all')
        robustness_summary.to_csv(os.path.join(result_dir, 'robustness_summary.csv'))

        # paired changes: corrupted minus clean, per subject, model, structure and metric
        clean = per_subject.xs('none', level='CONDITION').rename('CLEAN_VALUE')
        changes = per_subject.drop('none', level='CONDITION').rename('VALUE').reset_index() \
            .merge(clean.reset_index(), on=['METRIC', 'LABEL', 'STRATEGY', 'SUBJECT'])
        changes['CHANGE_CORRUPTED_MINUS_CLEAN'] = changes['VALUE'] - changes['CLEAN_VALUE']
        changes.to_csv(os.path.join(result_dir, 'robustness_paired_changes.csv'), index=False)

        robust_stats = []
        for condition in condition_order:
            table = paired_statistics(robust_results[robust_results['CONDITION'] == condition])
            table.insert(0, 'CONDITION', condition)
            robust_stats.append(table)
        pd.concat(robust_stats).to_csv(os.path.join(result_dir, 'robustness_statistics.csv'), index=False)

        stab_records = pd.DataFrame(stability_records)
        stab_records['CONDITION'] = stab_records['ARTIFACT'] + '_' + stab_records['LEVEL']
        stab = stab_records.groupby(['FEATURE', 'CONDITION'])['CORRELATION'].mean() \
            .unstack('CONDITION').reindex(index=feature_names, columns=condition_order[1:])
        stab.to_csv(os.path.join(result_dir, 'feature_stability.csv'))
        fsel.save_heatmap(stab.T, os.path.join(result_dir, 'feature_stability.png'),
                          'Feature stability: correlation clean vs artifact (1 = unchanged)')
        quality = robust.feature_quality_table(stab, selection_frequency)
        quality.to_csv(os.path.join(result_dir, 'feature_quality.csv'))

    with open(os.path.join(result_dir, 'settings.json'), 'w') as f:
        json.dump({'feature_names': feature_names, 'radiomics_features': radiomics_features if radiomics else None,
                   'texture_spacing_mm': texture_spacing if glcm else None, 'filters': filters,
                   'boruta_seeds': list(boruta_seeds), 'n_per_class': n_per_class, 'repeats': repeats,
                   'artifacts': artifacts, 'artifact_levels': list(artifact_levels),
                   'artifact_repetitions': artifact_repetitions,
                   'artifact_strengths': {a: robust.LEVELS[a] for a in artifacts},
                   'postprocess': str(post_processor) if post_processor else None,
                   'forest_params': fsel.FOREST_PARAMS, 'train_dir': data_train_dir,
                   'splits': [{'name': n, 'train': tr, 'eval': sorted(ev)} for n, tr, ev in splits]},
                  f, indent=2)

    print('\nMean (std) per strategy over all evaluated subjects and repeats '
          '(Dice: higher is better, HD95 in mm: lower is better)')
    means = results[results['METRIC'].isin(TESTED_METRICS)].groupby(['METRIC', 'LABEL', 'STRATEGY'])['VALUE'] \
        .mean().unstack('STRATEGY')
    print(means[[s for s in STRATEGIES if s in means.columns]].round(3).to_string())
    if not statistics.empty:
        n_subjects = results['SUBJECT'].nunique()
        note = ' (with fewer than 6 subjects p can never be < 0.05)' if n_subjects < 6 else ''
        print('\nPaired comparisons over {} subjects (Wilcoxon signed-rank){}'.format(n_subjects, note))
        shown = statistics[statistics['METRIC'].isin(['DICE', 'HDRFDST95'])]
        print(shown.round(4).to_string(index=False))
        print('(precision and recall comparisons: see statistics.csv)')
    if robustness_summary is not None:
        print('\nRobustness (first repeat): mean Dice on clean (none) and corrupted images')
        print(robustness_summary.loc['DICE'].round(3).to_string())
        print('\nMost and least stable features (mean correlation clean vs artifact)')
        ranking = quality['MEAN_STABILITY']
        print(pd.concat([ranking.head(8), ranking.tail(8)]).round(3).to_string())
    print('\nResults written to', result_dir)


if __name__ == "__main__":
    """The program's entry point."""

    script_dir = os.path.dirname(sys.argv[0])

    parser = argparse.ArgumentParser(description='Medical image analysis pipeline for brain tissue segmentation')

    parser.add_argument('--result_dir', type=str,
                        default=os.path.normpath(os.path.join(script_dir, './mia-result')),
                        help='Directory for results.')
    parser.add_argument('--data_atlas_dir', type=str,
                        default=os.path.normpath(os.path.join(script_dir, '../data/atlas')),
                        help='Directory with atlas data.')
    parser.add_argument('--data_train_dir', type=str,
                        default=os.path.normpath(os.path.join(script_dir, '../data/train/')),
                        help='Directory with training data.')
    parser.add_argument('--data_test_dir', type=str,
                        default=os.path.normpath(os.path.join(script_dir, '../data/test/')),
                        help='Directory with test data (only used without --cv_folds / --validation_subjects).')
    parser.add_argument('--cv_folds', type=int, default=0,
                        help='K-fold cross-validation over the training subjects (e.g. 4).')
    parser.add_argument('--validation_subjects', type=str, nargs='+', default=None,
                        help='Subject IDs from the training folder to hold out and evaluate on, '
                             'e.g. --validation_subjects 100307 100408 105014 113619 114419')
    parser.add_argument('--repeats', type=int, default=1,
                        help='Repeat everything with different seeds (sampling, forests, Boruta).')
    parser.add_argument('--no_radiomics', action='store_true', help='Do not compute PyRadiomics features.')
    parser.add_argument('--no_filters', action='store_true', help='Do not compute Gaussian/LoG filter features.')
    parser.add_argument('--glcm', action='store_true',
                        help='Also compute PyRadiomics GLCM texture features (on a coarser grid, slow).')
    parser.add_argument('--texture_spacing', type=float, default=2.0,
                        help='Grid spacing in mm for the GLCM features (2 mm = ~8x faster than 1 mm).')
    parser.add_argument('--cache_dir', type=str,
                        default=os.path.normpath(os.path.join(script_dir, './feature-cache')),
                        help='Directory to cache radiomics feature maps between runs ("" to disable).')
    parser.add_argument('--boruta_seeds', type=int, nargs='+', default=[42, 7, 21, 84, 123],
                        help='Seeds for the repeated Boruta runs.')
    parser.add_argument('--n_per_class', type=int, default=500,
                        help='Voxels per class for SHAP and per side for Boruta.')
    parser.add_argument('--skip_selection', action='store_true',
                        help='Skip Boruta and the selected-features model.')
    parser.add_argument('--no_segmentations', action='store_true', help='Do not save segmentation images.')
    parser.add_argument('--artifacts', type=str, nargs='+', default=None, choices=robust.ARTIFACTS,
                        help='TorchIO artifacts for the robustness analysis, e.g. --artifacts noise biasfield blur '
                             'motion ghosting noise_post (run in the first repeat, on the evaluation subjects).')
    parser.add_argument('--artifact_levels', type=str, nargs='+', default=['low', 'high'], choices=['low', 'high'],
                        help='Artifact strengths (see LEVELS in mialab/utilities/robustness.py).')
    parser.add_argument('--artifact_repetitions', type=int, default=1,
                        help='Random draws per artifact and strength (averaged within each subject).')
    parser.add_argument('--save_slices', type=str, nargs='+', default=None,
                        help='Subject IDs (evaluation subjects) to save slice images for, for every condition.')
    parser.add_argument('--postprocess', action='store_true',
                        help='Also evaluate every model after post-processing (keep the largest connected region of '
                             'white/grey matter and the two largest of hippocampus, amygdala and thalamus); the '
                             'post-processed results are named <model>_pp and compared with the raw ones.')
    parser.add_argument('--slice_structure', type=str, default='Amygdala', choices=list(LABEL_IDS),
                        help='Structure shown in the slice images (slice with the most ground-truth voxels).')

    args = parser.parse_args()
    main(args.result_dir, args.data_atlas_dir, args.data_train_dir, args.data_test_dir,
         radiomics=not args.no_radiomics, glcm=args.glcm, texture_spacing=args.texture_spacing,
         filters=not args.no_filters, cache_dir=args.cache_dir or None, boruta_seeds=tuple(args.boruta_seeds),
         n_per_class=args.n_per_class, skip_selection=args.skip_selection,
         validation_subjects=args.validation_subjects, cv_folds=args.cv_folds, repeats=args.repeats,
         save_segmentations=not args.no_segmentations, artifacts=args.artifacts,
         artifact_levels=tuple(args.artifact_levels), artifact_repetitions=args.artifact_repetitions,
         save_slices=args.save_slices, slice_structure=args.slice_structure, postprocess=args.postprocess)
