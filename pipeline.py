"""A medical image analysis pipeline.

Brain tissue segmentation with random forests, plus label-specific feature selection (luisa-branch):

    1. Pre-processing: registration, skull stripping, z-score normalization inside the brain mask (TorchIO)
    2. Features: atlas coordinates, T1/T2 intensity and gradient, PyRadiomics voxel features for T1 and T2
    3. Training (training subjects only):
         A  multiclass_all : one multiclass random forest, all features (baseline)
         -  SHAP on model A, per structure
         -  Boruta per structure (structure vs rest), repeated over seeds -> selected feature sets
         B  ovr_all        : one binary forest per class, all features (matched reference)
         C  ovr_selected   : one binary forest per class, each structure uses only its selected features
    4. Testing: every model segments every test subject. Prediction and ground truth are skull-stripped with the
       brain mask before Dice and HD95 are computed.

Comparing B and C isolates the effect of feature selection (same architecture, only the inputs differ).
Comparing A and B shows the effect of the architecture (multiclass vs one-vs-rest).

IMPORTANT: everything in step 3 uses the training subjects only. For model development, hold out validation subjects
with --validation_subjects (they are removed from training and evaluated instead of the test folder) and keep the
official test set for one final run.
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
import pymia.evaluation.writer as writer

try:
    import mialab.data.structure as structure
    import mialab.filtering.feature_extraction as fltr_feat
    import mialab.utilities.feature_selection as fsel
    import mialab.utilities.file_access_utilities as futil
    import mialab.utilities.pipeline_utilities as putil
except ImportError:
    # Append the MIALab root directory to Python path
    sys.path.insert(0, os.path.join(os.path.dirname(sys.argv[0]), '..'))
    import mialab.data.structure as structure
    import mialab.filtering.feature_extraction as fltr_feat
    import mialab.utilities.feature_selection as fsel
    import mialab.utilities.file_access_utilities as futil
    import mialab.utilities.pipeline_utilities as putil

LOADING_KEYS = [structure.BrainImageTypes.T1w,
                structure.BrainImageTypes.T2w,
                structure.BrainImageTypes.GroundTruth,
                structure.BrainImageTypes.BrainMask,
                structure.BrainImageTypes.RegistrationTransform]  # the list of data we will load

#: Optional (slow) PyRadiomics texture features, enabled with --glcm
GLCM_FEATURES = {'glcm': ['Contrast', 'Correlation', 'JointEntropy', 'Idm']}

STRATEGIES = ['multiclass_all', 'ovr_all', 'ovr_selected']


def crawl(directory: str) -> dict:
    """Finds the subjects in a data directory."""
    crawler = futil.FileSystemDataCrawler(directory, LOADING_KEYS, futil.BrainImageFilePathGenerator(),
                                          futil.DataDirectoryFilter())
    return crawler.data


def results_table(results) -> pd.DataFrame:
    """Converts pymia evaluation results into a DataFrame (one row per subject, label and metric)."""
    return pd.DataFrame([{'SUBJECT': r.id_, 'LABEL': r.label, 'METRIC': r.metric, 'VALUE': r.value}
                         for r in results])


def main(result_dir: str, data_atlas_dir: str, data_train_dir: str, data_test_dir: str, radiomics: bool = True,
         glcm: bool = False, cache_dir: str = None, boruta_seeds=(42, 7, 21, 84, 123), n_per_class: int = 500,
         skip_selection: bool = False, validation_subjects=None):
    """Brain tissue segmentation using random forests, with SHAP/Boruta label-specific feature selection."""
    np.random.seed(42)  # reproducible training voxel sampling

    t = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    result_dir = fsel.ensure_dir(os.path.join(result_dir, t))
    analysis_dir = fsel.ensure_dir(os.path.join(result_dir, 'feature_analysis'))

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
                          'radiomics_feature': radiomics,
                          'radiomics_features': radiomics_features,
                          'radiomics_settings': dict(fltr_feat.DEFAULT_RADIOMICS_SETTINGS),
                          'feature_cache_dir': cache_dir}

    # split: with --validation_subjects, those subjects are taken out of the training folder and used for evaluation
    train_data = crawl(data_train_dir)
    if validation_subjects:
        missing = [s for s in validation_subjects if s not in train_data]
        if missing:
            raise ValueError('Validation subjects not found in {}: {}'.format(data_train_dir, missing))
        eval_data = {s: train_data.pop(s) for s in validation_subjects}
        eval_source = 'validation subjects from {}'.format(data_train_dir)
    else:
        eval_data = crawl(data_test_dir)
        eval_source = data_test_dir
    print('Training on {} subjects, evaluating on {} subjects ({})'.format(len(train_data), len(eval_data),
                                                                           eval_source))

    # ------------------------------------------------------------------------------------------------- training
    print('-' * 5, 'Training...')
    images = putil.pre_process_batch(train_data, pre_process_params, multi_process=False)
    feature_names = images[0].feature_names
    data_train = np.concatenate([img.feature_matrix[0] for img in images])
    labels_train = np.concatenate([img.feature_matrix[1] for img in images]).squeeze()
    del images
    print(' {} training voxels, {} features'.format(*data_train.shape))
    print(' Features:', ', '.join(feature_names))

    models = {}
    start_time = timeit.default_timer()
    models['multiclass_all'] = fsel.make_forest().fit(data_train, labels_train)
    print(' Multiclass forest trained in {:.1f} s'.format(timeit.default_timer() - start_time))

    # SHAP and Boruta (training data only)
    print('-' * 5, 'SHAP...')
    shap_table = fsel.shap_importance(models['multiclass_all'], data_train, labels_train, feature_names,
                                      n_per_class=n_per_class)
    shap_table.to_csv(os.path.join(analysis_dir, 'shap_importance.csv'))
    fsel.save_heatmap(shap_table, os.path.join(analysis_dir, 'shap_relative_importance.png'),
                      'Relative SHAP importance (each structure sums to 1)', normalize_rows=True)

    feature_sets = None
    if not skip_selection:
        print('-' * 5, 'Boruta ({} seeds per structure)...'.format(len(boruta_seeds)))
        start_time = timeit.default_timer()
        boruta_rates, feature_sets = fsel.boruta_selection(data_train, labels_train, feature_names,
                                                           seeds=boruta_seeds, n_per_class=n_per_class)
        print(' Boruta done in {:.1f} s'.format(timeit.default_timer() - start_time))
        boruta_rates.to_csv(os.path.join(analysis_dir, 'boruta_confirmation_rates.csv'))
        fsel.save_heatmap(boruta_rates, os.path.join(analysis_dir, 'boruta_confirmation_rates.png'),
                          'Boruta confirmation rate across seeds')
        fsel.save_feature_sets(feature_sets, feature_names, os.path.join(analysis_dir, 'selected_features.json'))
        for name, selected in feature_sets.items():
            note = '' if selected else '  (none confirmed: this structure falls back to all features)'
            print(' {:<12} keeps {:>3} / {} features{}'.format(name, len(selected), len(feature_names), note))
        noise_rate = boruta_rates[fsel.NOISE_FEATURE].mean()
        print(' Noise control confirmed in {:.0%} of runs (should be ~0%)'.format(noise_rate))

    print('-' * 5, 'One-vs-rest forests...')
    models['ovr_all'] = fsel.OneVsRestForests(feature_names).fit(data_train, labels_train)
    if feature_sets is not None:
        models['ovr_selected'] = fsel.OneVsRestForests(feature_names, feature_sets).fit(data_train, labels_train)
    del data_train, labels_train

    # -------------------------------------------------------------------------------------------------- testing
    print('-' * 5, 'Testing...')
    evaluators = {name: putil.init_evaluator() for name in models}
    test_params = dict(pre_process_params, training=False)

    for id_, paths in eval_data.items():
        img = putil.pre_process(id_, dict(paths), **test_params)  # one subject at a time to save memory
        brain_mask = img.images[structure.BrainImageTypes.BrainMask]
        ground_truth = putil.mask_with_brain(img.images[structure.BrainImageTypes.GroundTruth], brain_mask)

        for name, model in models.items():
            start_time = timeit.default_timer()
            predictions = model.predict(img.feature_matrix[0]).astype(np.uint8)
            # voxels outside the brain mask are background
            prediction = putil.rows_to_image(predictions, img.feature_voxels, img.image_properties, background=0)
            prediction = putil.mask_with_brain(prediction, brain_mask)
            print(' {:<15} {:<15} {:.1f} s'.format(id_, name, timeit.default_timer() - start_time))

            evaluators[name].evaluate(prediction, ground_truth, img.id_)
            sitk.WriteImage(prediction, os.path.join(result_dir, '{}_{}_SEG.mha'.format(img.id_, name)), True)

        img.feature_matrix = None

    # ------------------------------------------------------------------------------------------------- results
    tables = []
    for name, evaluator in evaluators.items():
        writer.CSVWriter(os.path.join(result_dir, 'results_{}.csv'.format(name))).write(evaluator.results)
        functions = {'MEAN': np.mean, 'STD': np.std}
        writer.CSVStatisticsWriter(os.path.join(result_dir, 'results_summary_{}.csv'.format(name)),
                                   functions=functions).write(evaluator.results)
        table = results_table(evaluator.results)
        table['STRATEGY'] = name
        tables.append(table)

    all_results = pd.concat(tables, ignore_index=True)
    all_results.to_csv(os.path.join(result_dir, 'results_all_strategies.csv'), index=False)
    comparison = all_results.pivot_table(index=['METRIC', 'LABEL'], columns='STRATEGY', values='VALUE',
                                         aggfunc='mean')
    comparison = comparison[[s for s in STRATEGIES if s in comparison.columns]]
    comparison.to_csv(os.path.join(result_dir, 'comparison_mean.csv'))

    with open(os.path.join(result_dir, 'settings.json'), 'w') as f:
        json.dump({'feature_names': feature_names, 'radiomics_features': radiomics_features if radiomics else None,
                   'boruta_seeds': list(boruta_seeds), 'n_per_class': n_per_class,
                   'forest_params': fsel.FOREST_PARAMS, 'train_dir': data_train_dir,
                   'train_subjects': sorted(train_data), 'eval_subjects': sorted(eval_data), 'eval_source': eval_source},
                  f, indent=2)

    print('\nMean per strategy (Dice: higher is better, HD95 in mm: lower is better)')
    print(comparison.round(3).to_string())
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
                        help='Directory with testing (or validation) data.')
    parser.add_argument('--no_radiomics', action='store_true',
                        help='Do not compute PyRadiomics features.')
    parser.add_argument('--glcm', action='store_true',
                        help='Also compute PyRadiomics GLCM texture features (slow: hours per subject).')
    parser.add_argument('--cache_dir', type=str,
                        default=os.path.normpath(os.path.join(script_dir, './feature-cache')),
                        help='Directory to cache radiomics feature maps between runs ("" to disable).')
    parser.add_argument('--boruta_seeds', type=int, nargs='+', default=[42, 7, 21, 84, 123],
                        help='Seeds for the repeated Boruta runs.')
    parser.add_argument('--n_per_class', type=int, default=500,
                        help='Voxels per class for SHAP and per side for Boruta.')
    parser.add_argument('--skip_selection', action='store_true',
                        help='Skip Boruta and the selected-features model.')
    parser.add_argument('--validation_subjects', type=str, nargs='+', default=None,
                        help='Subject IDs from the training folder to hold out and evaluate on instead of the test '
                             'folder, e.g. --validation_subjects 100307 100408 105014 113619 114419')

    args = parser.parse_args()
    main(args.result_dir, args.data_atlas_dir, args.data_train_dir, args.data_test_dir,
         radiomics=not args.no_radiomics, glcm=args.glcm, cache_dir=args.cache_dir or None,
         boruta_seeds=tuple(args.boruta_seeds), n_per_class=args.n_per_class,
         skip_selection=args.skip_selection, validation_subjects=args.validation_subjects)
