"""Feature analysis and label-specific feature selection.

All functions here only ever see TRAINING data:

- :func:`shap_importance`: mean |SHAP| of a multiclass random forest, per structure.
- :func:`boruta_selection`: Boruta, one structure vs the rest, repeated over several seeds, with a random-noise
  control column. A feature is *selected* for a structure if it is confirmed in every seed.
- :class:`OneVsRestForests`: one binary random forest per class, each on its own feature subset. With
  ``feature_sets=None`` every forest uses all features (the matched reference); with the Boruta sets each
  structure uses only its selected features. Predictions are combined with an argmax over the per-class
  probabilities.
"""
import json
import os
import typing as t

import numpy as np
import pandas as pd
import sklearn.ensemble as sk_ensemble

#: Structure names of the foreground labels
LABEL_NAMES = {1: 'WhiteMatter', 2: 'GreyMatter', 3: 'Hippocampus', 4: 'Amygdala', 5: 'Thalamus'}

#: Random forest settings shared by every model, so that comparisons only differ in the input features
FOREST_PARAMS = {'n_estimators': 42, 'max_depth': 10, 'n_jobs': -1, 'random_state': 42}

NOISE_FEATURE = 'Control_Noise'


def balanced_sample(labels: np.ndarray, classes: t.Iterable[int], n_per_class: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Returns row indices with (at most) n_per_class rows per class."""
    indices = []
    for cls in classes:
        cls_idx = np.flatnonzero(labels == cls)
        if cls_idx.size == 0:
            continue
        indices.append(rng.choice(cls_idx, size=min(n_per_class, cls_idx.size), replace=False))
    return np.concatenate(indices)


def make_forest(**overrides) -> sk_ensemble.RandomForestClassifier:
    """Creates a random forest with the shared settings."""
    params = dict(FOREST_PARAMS)
    params.update(overrides)
    return sk_ensemble.RandomForestClassifier(**params)


# ---------------------------------------------------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------------------------------------------------

def shap_importance(forest: sk_ensemble.RandomForestClassifier, data: np.ndarray, labels: np.ndarray,
                    feature_names: t.List[str], n_per_class: int = 500, seed: int = 42) -> pd.DataFrame:
    """Mean absolute SHAP value of each feature for each structure.

    The explanation sample is balanced (n_per_class training voxels per class). For each structure, the
    contributions to that structure's output are averaged over the whole sample.

    Returns:
        pd.DataFrame: rows = structures, columns = features, values = mean |SHAP|.
    """
    import shap

    rng = np.random.default_rng(seed)
    idx = balanced_sample(labels, forest.classes_, n_per_class, rng)
    explainer = shap.TreeExplainer(forest)
    values = explainer.shap_values(data[idx], check_additivity=False)

    # SHAP returns either a list (one array per class) or an array of shape (samples, features, classes)
    if isinstance(values, list):
        per_class = {cls: np.abs(v).mean(axis=0) for cls, v in zip(forest.classes_, values)}
    else:
        per_class = {cls: np.abs(values[:, :, i]).mean(axis=0) for i, cls in enumerate(forest.classes_)}

    rows = {LABEL_NAMES[cls]: per_class[cls] for cls in LABEL_NAMES if cls in per_class}
    return pd.DataFrame.from_dict(rows, orient='index', columns=feature_names)


# ---------------------------------------------------------------------------------------------------------------------
# Boruta
# ---------------------------------------------------------------------------------------------------------------------

def boruta_selection(data: np.ndarray, labels: np.ndarray, feature_names: t.List[str],
                     seeds: t.Sequence[int] = (42, 7, 21, 84, 123), n_per_class: int = 500,
                     max_iter: int = 100) -> t.Tuple[pd.DataFrame, t.Dict[str, t.List[str]]]:
    """Runs Boruta for each structure (structure vs the rest), repeated over several seeds.

    A Gaussian noise column is added as a sanity check: Boruta should (almost) never confirm it.
    It is never used for segmentation.

    Returns:
        (pd.DataFrame, dict): Confirmation rate per structure (rows) and feature (columns, incl. the noise
        control), and the selected feature names per structure (confirmed in every seed).
    """
    from boruta import BorutaPy

    names = list(feature_names) + [NOISE_FEATURE]
    rates = {}
    selected = {}

    for label, label_name in LABEL_NAMES.items():
        confirmed_counts = np.zeros(len(names))
        for seed in seeds:
            rng = np.random.default_rng(seed)
            positive = np.flatnonzero(labels == label)
            negative = np.flatnonzero(labels != label)
            if positive.size == 0:
                break
            idx = np.concatenate([rng.choice(positive, min(n_per_class, positive.size), replace=False),
                                  rng.choice(negative, min(n_per_class, negative.size), replace=False)])
            x = np.column_stack([data[idx], rng.normal(size=idx.size)])
            y = (labels[idx] == label).astype(int)

            estimator = sk_ensemble.RandomForestClassifier(n_jobs=-1, max_depth=5, class_weight='balanced',
                                                           random_state=seed)
            boruta = BorutaPy(estimator, n_estimators='auto', max_iter=max_iter, random_state=seed, verbose=0)
            boruta.fit(x, y)
            confirmed_counts += boruta.support_.astype(float)

        rates[label_name] = confirmed_counts / len(seeds)
        selected[label_name] = [n for n, r in zip(feature_names, rates[label_name][:-1]) if r == 1.0]

    return pd.DataFrame.from_dict(rates, orient='index', columns=names), selected


# ---------------------------------------------------------------------------------------------------------------------
# One-vs-rest forests
# ---------------------------------------------------------------------------------------------------------------------

class OneVsRestForests:
    """One binary random forest per class (background included), combined by argmax.

    Args:
        feature_names (List[str]): Names of all feature columns.
        feature_sets (dict): Optional mapping structure name -> list of feature names to use. Classes without
            an entry (and the background) use all features.
        seed (int): Random state of the forests.
    """

    def __init__(self, feature_names: t.List[str], feature_sets: t.Dict[str, t.List[str]] = None, seed: int = 42):
        self.seed = seed
        self.feature_names = list(feature_names)
        self.feature_sets = feature_sets or {}
        self.classes_ = None
        self.forests = {}
        self.columns = {}

    def _columns_for(self, cls: int) -> np.ndarray:
        names = self.feature_sets.get(LABEL_NAMES.get(cls, ''), None)
        if not names:  # no set or an empty set: fall back to all features
            return np.arange(len(self.feature_names))
        return np.array([self.feature_names.index(n) for n in names])

    def fit(self, data: np.ndarray, labels: np.ndarray):
        """Fits one binary forest per class."""
        self.classes_ = np.unique(labels)
        for cls in self.classes_:
            cols = self._columns_for(cls)
            forest = make_forest(class_weight='balanced', random_state=self.seed)
            forest.fit(data[:, cols], (labels == cls).astype(int))
            self.forests[cls] = forest
            self.columns[cls] = cols
        return self

    def predict_proba(self, data: np.ndarray) -> np.ndarray:
        """Per-class probability of each forest's positive class (columns follow ``classes_``)."""
        return np.column_stack([self.forests[cls].predict_proba(data[:, self.columns[cls]])[:, 1]
                                for cls in self.classes_])

    def predict(self, data: np.ndarray) -> np.ndarray:
        """Predicts the class with the highest score."""
        return self.classes_[np.argmax(self.predict_proba(data), axis=1)]


# ---------------------------------------------------------------------------------------------------------------------
# Saving and plotting
# ---------------------------------------------------------------------------------------------------------------------

def save_heatmap(table: pd.DataFrame, path: str, title: str, normalize_rows: bool = False):
    """Saves a heatmap with features on the y-axis and structures on the x-axis."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    values = table.copy()
    if normalize_rows:
        values = values.div(values.sum(axis=1).replace(0, 1), axis=0)
    values = values.T  # features as rows

    fig, ax = plt.subplots(figsize=(1.6 * values.shape[1] + 4, 0.35 * values.shape[0] + 2))
    im = ax.imshow(values.values, aspect='auto', cmap='viridis', vmin=0, vmax=max(values.values.max(), 1e-9))
    ax.set_xticks(range(values.shape[1]))
    ax.set_xticklabels(values.columns, rotation=30, ha='right')
    ax.set_yticks(range(values.shape[0]))
    ax.set_yticklabels(values.index)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, '{:.2f}'.format(values.values[i, j]), ha='center', va='center', color='w', fontsize=7)
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_feature_sets(feature_sets: t.Dict[str, t.List[str]], all_features: t.List[str], path: str):
    """Saves the selected feature sets (and the features each structure dropped) as JSON."""
    out = {name: {'n_selected': len(sel), 'selected': sel,
                  'dropped': [f for f in all_features if f not in sel]}
           for name, sel in feature_sets.items()}
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)


def ensure_dir(path: str) -> str:
    """Creates a directory if needed and returns it."""
    os.makedirs(path, exist_ok=True)
    return path
