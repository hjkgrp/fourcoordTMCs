import shap
import numpy as np
import pandas as pd
import pickle as pkl
import matplotlib.pyplot as plt

from sklearn.linear_model import RidgeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import KFold, GroupKFold, GroupShuffleSplit
from sklearn import metrics

from hyperopt import hp, tpe, fmin, Trials
from functools import partial

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from fcTMCml.feature_selection import select_features_permutation_importance

from fcTMCml.constants import feature_target_dir, SHAP_directory, cache_dir
from fcTMCml.tools import load_features, plot_confusion_matrix, make_dir, plot_AUC, plot_classifier_probabilities, plot_learning_curve

from os import path, environ
from collections import Counter


def complex_groups(target_names: np.array) -> np.array:
    """HS and LS structures of the same complex (same metal, oxidation state and ligands) form one group"""
    return np.array([name.split("_spin_")[0] + name.split("_ligstr_")[1] for name in target_names])


def ligand_splits(target_names: np.array, n_splits: int = 5, seed: int = 128) -> list:
    """
    Ligand-stratified splits: the ligands are distributed over n_splits groups; for each group, the test fold
    contains all structures with at least one ligand of the group and the training fold all structures without
    any of these ligands. Structures with ligands of several groups appear in several test folds.
    """
    ligands = [set(name.split("_ligstr_")[1].split("_")) for name in target_names]
    order = np.random.default_rng(seed).permutation(sorted(set().union(*ligands)))
    splits = []
    for k in range(n_splits):
        held_out = set(order[k::n_splits])
        test = np.array([i for i, ligs in enumerate(ligands) if ligs & held_out])
        train = np.array([i for i, ligs in enumerate(ligands) if not ligs & held_out])
        splits.append((train, test))
    return splits


def tune(optimize, X: np.array, y: np.array, groups: np.array) -> dict:
    """
    Hyperparameter optimization on an inner 80/20 split of the (non-oversampled) training data, grouped by complex.
    SMOTE is applied to the inner training part only, the inner validation part contains real structures only.
    """
    inner_train, inner_val = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=128).split(X, y, groups))
    X_inner, y_inner = SMOTE(sampling_strategy=1, random_state=128, k_neighbors=5).fit_resample(X[inner_train], y[inner_train])
    return optimize(X_inner, X[inner_val], y_inner, y[inner_val])


def k_folds(model, optimize,
            X: np.array, y: np.array, target_names: np.array, splits: list,
            return_clf: bool = False, feature_names=None,
            feature_groups=None, run_ident=""):
    """
    Nested K-Fold cross validation for a Classifier Model: per outer training fold SMOTE, feature selection
    and hyperparameter optimization (inner split); scores on the original (non-oversampled) outer test fold

    Parameters:
    -----------
    model: class
        RidgeClassifier or RandomForestClassifier
    optimize: function
        hyperparameter optimization (rc_optimization or rfc_optimization)
    X: np.array
        feature vector
    y: np.array
        one-hot encoded target vector
    splits: list
        (train_index, test_index) of the outer folds
    return_clf: bool
        if True the classifier will be returnee along with k-fold scores

    Returns:
    --------
    accuracy: float
        average of model accuracy over k-folds
    ppv: float
    sensitivities: float
    f_scores: float
    clf: ClassifierMixin
        only if return_clf is set to true
    """
    groups = complex_groups(target_names)
    accuracy_score = []
    ppvs = []
    sensitivities = []
    f_scores = []
    balanced_accuracies = []
    failed_names_positives = []
    failed_names_negatives = []
    conf_mat = np.zeros((2, 2))
    hyperparams_per_fold = []
    for k, (train_index, test_index) in enumerate(splits):
        X_train_plain, X_test = X[train_index], X[test_index]
        y_train_plain, y_test = y[train_index], y[test_index]
        current_target_names = target_names[test_index]
        X_train, y_train = SMOTE(sampling_strategy=1,
                                 random_state=128, k_neighbors=5).fit_resample(X_train_plain, y_train_plain)
        *_, indices = select_features_permutation_importance(X_train, y_train, run_ident=f"{run_ident}_fold_{k}",
                                                             cache_dir=cache_dir,
                                                             permutation_importance_subdir="classification_permutation_importances_mean/",
                                                             feature_names=feature_names, feature_groups=feature_groups, init_run=False,
                                                             maximum_retained_features=10)
        hyperparams = tune(optimize, X_train_plain[:, indices], y_train_plain, groups[train_index])
        hyperparams_per_fold.append(hyperparams)
        X_train, X_test = X_train[:, indices], X_test[:, indices]
        clf = model(**hyperparams, random_state=128)
        # verify that the splits are equally distributed among the classes
        # print(np.count_nonzero(y_train), " / ", y_train.shape[0], " square_planar / total datapoints in training set")
        # print(np.count_nonzero(y_test), " / ", y_test.shape[0], " square_planar / total datapoints in testing set")
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)
        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = metrics.roc_curve(y_test, proba)
            data = roc_data.setdefault(run_ident, {"fpr": [], "tpr": [], "tprs": [], "aucs": [], "probs": [], "refs": []})
            data["fpr"].append(fpr)
            data["tpr"].append(tpr)
            data["tprs"].append(np.interp(np.linspace(0, 1, 100), fpr, tpr))
            data["tprs"][-1][0] = 0.0
            data["aucs"].append(metrics.auc(fpr, tpr))
            data["probs"] += list(proba)
            data["refs"] += list(y_test)
        score = metrics.accuracy_score(y_test, pred)
        ppv = metrics.precision_score(y_test, pred)
        sensitivity = metrics.recall_score(y_test, pred)
        f_score = metrics.f1_score(y_test, pred)
        balanced_accuracy = metrics.balanced_accuracy_score(y_test, pred)
        conf_mat += metrics.confusion_matrix(y_test, pred)
        accuracy_score += [score]
        ppvs += [ppv]
        sensitivities += [sensitivity]
        f_scores += [f_score]
        balanced_accuracies += [balanced_accuracy]
        failed_mask_negatives = list(y_test[y_test == 0] != pred[y_test == 0])
        failed_mask_positives = list(y_test[y_test == 1] != pred[y_test == 1])
        failed_names_positives += list(current_target_names[y_test == 1][failed_mask_positives])
        failed_names_negatives += list(current_target_names[y_test == 0][failed_mask_negatives])
    stds = {"score": np.std(accuracy_score), "ppv": np.std(ppvs), "sensitivity": np.std(sensitivities), "f_score": np.std(f_scores),
            "balanced_accuracy": np.std(balanced_accuracies)}
    print(run_ident, "hyperparameters per fold:", hyperparams_per_fold)
    if return_clf:
        return np.average(accuracy_score), np.average(ppvs), np.average(sensitivities), np.average(f_scores), conf_mat, failed_names_negatives, \
            failed_names_positives, np.average(balanced_accuracies), stds, clf
    return np.average(accuracy_score), np.average(ppvs), np.average(sensitivities), np.average(f_scores), conf_mat, failed_names_negatives, \
        failed_names_positives, np.average(balanced_accuracies), stds


def grid_search_rfc(X: np.array, y: np.array):
    """
    run grid search for the RandomForestClassifier

    Parameters:
    -----------
    X: np.array
        feature vector
    y: np.array
        one-hot encoded target vector

    Returns:
    --------
    best_hyperparams: dict
        best hyperparameters

    """
    # RFC (takes care of K-Fold internally)
    print("\n RFC")
    clf = RandomForestClassifier(random_state=128)
    n_estimators = [10, 100, 1000]
    max_features = ["log2", 'sqrt', 'log2']
    criterion = ["entropy", "gini"]
    min_samples_split = [.00001, .0001, 0.001, 0.01, 0.1, 0.2]
    grid = dict(n_estimators=n_estimators, max_features=max_features, min_samples_split=min_samples_split, criterion=criterion)
    kf = KFold(n_splits=10, shuffle=True, random_state=128)
    grid_search = GridSearchCV(estimator=clf, param_grid=grid, n_jobs=-1, cv=kf, scoring='accuracy', error_score=0)
    grid_result = grid_search.fit(X, y)
    return grid_result.best_params_


def train_rfc_hyperopt(hyperparams: dict,
                       X_train: np.array, X_val: np.array,
                       y_train: np.array, y_val: np.array,
                       return_model: bool = False):
    '''
    Train a RandomForestClassifiert model at given hyperparameters.

    Parameters:
    -----------
    hyperparams: dict
        hyperparameters for RFC
    X_train: np.array
        training data inputs
    X_val: np.array
        validation data inputs
    y_train: np.array
        training data targets
    y_val: np.array
        validation data targets
    return_model: bool (default False)
        if True, return model instead of 1 - accuracy

    Returns:
    --------
    1 - accuracy: float
        1 - accuracy to convert this into a minimization problem
    '''
    rfc = RandomForestClassifier(n_estimators=hyperparams["n_estimators"], max_features=hyperparams["max_features"],
                                 min_samples_split=hyperparams["min_samples_split"], criterion=hyperparams["criterion"],
                                 min_samples_leaf=hyperparams["min_samples_leaf"], random_state=128)
    rfc.fit(X_train, y_train)
    if return_model:
        return rfc
    y_pred = rfc.predict(X_val)
    acc = metrics.accuracy_score(y_val, y_pred)
    return 1 - acc


def rfc_optimization(X_train: np.array, X_val: np.array,
                     y_train: np.array, y_val: np.array):
    '''
    RandomForestClassifier hyperparameters optimization with hyperopt.

    Parameters:
    -----------
    X_train: np.array
        raining data inputs
    y_train: np.array
        training data targets
    X_val: np.array
        validation data inputs
    y_val: np.array
        validation data targets

    Returns:
    --------
    best_hyperparams: dict
        best hyperparameters
    '''
    # print("---hyperopt---")
    max_features = ["log2", 'sqrt']
    criterion = ["entropy", "gini"]
    space = {"n_estimators": hp.randint("n_estimators", 10, 100),
             "max_features": hp.choice("max_features", max_features),
             "criterion": hp.choice("criterion", criterion),
             "min_samples_split": hp.loguniform("min_samples_split", np.log(1e-7), np.log(2e-1)),
             "min_samples_leaf": hp.loguniform("min_samples_leaf", np.log(1e-7), np.log(1e-1)),
             }
    objective_func = partial(train_rfc_hyperopt,
                             X_train=X_train,
                             X_val=X_val,
                             y_train=y_train,
                             y_val=y_val)
    trials = Trials()
    best = fmin(objective_func,
                space,
                algo=tpe.suggest,
                trials=trials,
                max_evals=200,
                rstate=np.random.default_rng(128)
                )
    best.update({"max_features": max_features[best['max_features']],
                 "criterion": criterion[best['criterion']]})
    print("best_perams: ", best)
    return best


def train_rc_hyperopt(hyperparams: dict,
                      X_train: np.array, X_val: np.array,
                      y_train: np.array, y_val: np.array,
                      return_model: bool = False) -> float:
    '''
    Train a RidgeClassifier model with given hyperparameters.

    Parameters:
    -----------
    hyperparams: dict
        hyperparameters for RFC
    X_train: np.array
        training data inputs
    X_val: np.array
        validation data inputs
    y_train: np.array
        training data targets
    y_val: np.array
        validation data targets
    return_model: bool (default False)
        if True, return model instead of 1 - accuracy

    Returns:
    --------
    1 - accuracy: float
        1 - accuracy to convert this into a minimization problem
    '''
    rc = RidgeClassifier(alpha=hyperparams["alpha"], tol=hyperparams["tol"], random_state=128)
    rc.fit(X_train, y_train)
    if return_model:
        return rc
    y_pred = rc.predict(X_val)
    acc = metrics.accuracy_score(y_val, y_pred)
    return 1 - acc


def rc_optimization(X_train: np.array, X_val: np.array,
                    y_train: np.array, y_val: np.array) -> dict:
    '''
    RidgeClassifier hyperparameters optimization with hyperopt.

    Parameters:
    -----------
    X_train: np.array
        raining data inputs
    y_train: np.array
        training data targets
    X_val: np.array
        validation data inputs
    y_val: np.array
        validation data targets

    Returns:
    --------
    best_hyperparams: dict
        best hyperparameters
    '''
    # print("---hyperopt---")
    space = {"alpha": hp.loguniform("alpha", np.log(1e-8), 1),
             "tol": hp.loguniform("tol", np.log(1e-12), np.log(1)),
             }
    objective_func = partial(train_rc_hyperopt,
                             X_train=X_train,
                             X_val=X_val,
                             y_train=y_train,
                             y_val=y_val)
    trials = Trials()
    best = fmin(objective_func,
                space,
                algo=tpe.suggest,
                trials=trials,
                max_evals=200,
                rstate=np.random.default_rng(128)
                )

    print("best_perams: ", best)
    return best


def print_table(acc_dict: dict, title: str):
    header = f"{'Feature set':<14} {'Model':<6} {'Accuracy':>15} {'Bal. accuracy':>15} {'Precision':>15} {'Sensitivity':>15} {'F1':>15}"
    print(f"\n{title} (mean ± std over folds)")
    print(header)
    print("-" * len(header))
    for key, res in acc_dict.items():
        feature_set = key.split(" ")[0].replace("_classification", "").replace("_cff", " + CFF").replace("RAC", "RACs")
        model = key.split(" ")[1]
        s = res["stds"]
        print(f"{feature_set:<14} {model:<6} "
              f"{res['score']:>8.2f} ± {s['score']:.2f} "
              f"{res['balanced_accuracy']:>8.2f} ± {s['balanced_accuracy']:.2f} "
              f"{res['ppv']:>8.2f} ± {s['ppv']:.2f} "
              f"{res['sensitivity']:>8.2f} ± {s['sensitivity']:.2f} "
              f"{res['f_score']:>8.2f} ± {s['f_score']:.2f}")


classification_in_subdir = "classification_rff_selection/"

# selected feature names of the global selection (feature_selection.py); used for SHAP, pies and learning curves only
_, feature_dict, feature_names_dict = load_features(feature_target_dir, classification_in_subdir, "classification")

raw_classification_targets, raw_feature_dict, raw_feature_names_dict, raw_feature_groups_dict = load_features(feature_target_dir, "classification_raw/",
                                                                                                              "classification", load_groups=True)

target_names = np.load(path.join(feature_target_dir, "classification_raw", "classification_target_names.npy"))
groups = complex_groups(target_names)
grouped_splits = list(GroupKFold(n_splits=5).split(raw_classification_targets, raw_classification_targets, groups))

make_dir(cache_dir + "classification_permutation_importances_mean")
make_dir("results/confusion_matrices")
make_dir("results/classifier")
make_dir(SHAP_directory)

random_seed = 423890532
environ['PYTHONHASHSEED'] = str(random_seed)
np.random.seed(random_seed)

acc_dict = {}
roc_data = {}
failed_names_dict = {}
for run_ident in feature_dict:
    feature_names = feature_names_dict[run_ident]
    X_raw = raw_feature_dict[run_ident]
    k_fold_params = dict(X=X_raw, y=raw_classification_targets, target_names=target_names, splits=grouped_splits,
                         feature_names=raw_feature_names_dict[run_ident], feature_groups=raw_feature_groups_dict[run_ident],
                         run_ident=run_ident, return_clf=True)
    avg_score, ppv, sensitivity, f_score, conf_mat, failed_names_negatives, failed_names_positives, balanced_accuracies, stds, clf = \
        k_folds(RidgeClassifier, rc_optimization, **k_fold_params)
    coeffs = clf.coef_

    print(run_ident + " RR (TPE): ", np.round(avg_score, 3), np.round(ppv, 2), np.round(sensitivity, 2), np.round(f_score, 2))

    acc_dict[run_ident + " RR (TPE): "] = {"score": avg_score, "ppv": ppv, "sensitivity": sensitivity, "f_score": f_score,
                                           "balanced_accuracy": balanced_accuracies, "coeffs": coeffs, "stds": stds}
    failed_names_dict["positives" + run_ident + " RR (TPE): "] = failed_names_positives
    failed_names_dict["negatives" + run_ident + " RR (TPE): "] = failed_names_negatives

    avg_score, ppv, sensitivity, f_score, conf_mat, failed_names_negatives, failed_names_positives, balanced_accuracies, stds, clf = \
        k_folds(RandomForestClassifier, rfc_optimization, **k_fold_params)
    coeffs = clf.feature_importances_

    # final model on the real structures with the globally selected features (feature_selection.py):
    # learning curve and SHAP only, not used for the scores above
    *_, selected = select_features_permutation_importance(X_raw, raw_classification_targets, run_ident=run_ident, cache_dir=cache_dir,
                                                          permutation_importance_subdir="classification_permutation_importances_mean/",
                                                          feature_names=raw_feature_names_dict[run_ident],
                                                          feature_groups=raw_feature_groups_dict[run_ident], init_run=False)
    X_selected = X_raw[:, selected]
    hyperparams = tune(rfc_optimization, X_selected, raw_classification_targets, groups)
    rfc_pipeline = Pipeline([("smote", SMOTE(sampling_strategy=1, random_state=128, k_neighbors=5)),
                             ("rfc", RandomForestClassifier(**hyperparams, random_state=128))])
    plot_learning_curve(X_selected, raw_classification_targets, rfc_pipeline,
                        f"results/classifier/RFC_{run_ident}_learning_curve.pdf", "RFC", groups)

    ##########################################################
    # Confusion matrix visualization and SHAP export for RFC #
    ##########################################################
    plot_confusion_matrix(conf_mat, f"results/confusion_matrices/{run_ident}_confusion_matrix.pdf")
    data = roc_data[run_ident]
    fig, ax = plt.subplots()
    for fpr, tpr in zip(data["fpr"], data["tpr"]):
        ax.plot(fpr, tpr, lw=1, alpha=0.3, label="ROC fold")
    plot_AUC(fig, ax, data["tprs"], data["aucs"], np.linspace(0, 1, 100), f"results/classifier/RFC_{run_ident}_auc.pdf")
    plot_classifier_probabilities(data["probs"], data["refs"], f"results/classifier/RFC_{run_ident}_probs.pdf", "RFC")
    print(run_ident, f"RFC AUC: {np.mean(data['aucs'])} pm {np.std(data['aucs'])}")

    # SHAP: model trained on the oversampled training part, explained on real held-out structures only
    shap_splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=128)
    shap_train, shap_test = next(shap_splitter.split(X_selected, raw_classification_targets, groups))
    smote = SMOTE(sampling_strategy=1, random_state=128, k_neighbors=5)
    X_smote, y_smote = smote.fit_resample(X_selected[shap_train], raw_classification_targets[shap_train])
    clf = RandomForestClassifier(**hyperparams, random_state=128)
    clf.fit(pd.DataFrame(X_smote, columns=feature_names), y_smote)
    X100 = shap.utils.sample(pd.DataFrame(X_selected[shap_train], columns=feature_names), 100)
    explainer = shap.Explainer(clf.predict_proba, X100)
    shap_values = explainer(pd.DataFrame(X_selected[shap_test], columns=feature_names))
    with open(SHAP_directory + run_ident + "_RFC_shap_values.pkl", 'wb') as f:
        pkl.dump(shap_values, f)

    print(run_ident + " RFC (TPE): ", np.round(avg_score, 3), np.round(ppv, 2), np.round(sensitivity, 2), np.round(f_score, 2))

    acc_dict[run_ident + " RFC (TPE): "] = {"score": avg_score, "ppv": ppv, "sensitivity": sensitivity, "f_score": f_score,
                                            "balanced_accuracy": balanced_accuracies, "coeffs": coeffs, "stds": stds}

    failed_names_dict["positives" + run_ident + " RFC (TPE): "] = failed_names_positives
    failed_names_dict["negatives" + run_ident + " RFC (TPE): "] = failed_names_negatives

# ligand-stratified CV (RFC): every test structure contains at least one ligand that is not in the training fold
ligand_acc_dict = {}
for run_ident in feature_dict:
    avg_score, ppv, sensitivity, f_score, conf_mat, _, _, balanced_accuracies, stds = \
        k_folds(RandomForestClassifier, rfc_optimization, raw_feature_dict[run_ident], raw_classification_targets, target_names,
                ligand_splits(target_names), feature_names=raw_feature_names_dict[run_ident],
                feature_groups=raw_feature_groups_dict[run_ident], run_ident=run_ident + "_ligand")
    ligand_acc_dict[run_ident + " RFC (TPE): "] = {"score": avg_score, "ppv": ppv, "sensitivity": sensitivity, "f_score": f_score,
                                                   "balanced_accuracy": balanced_accuracies, "stds": stds}
    print(run_ident, f"RFC ligand-split AUC: {np.mean(roc_data[run_ident + '_ligand']['aucs'])} pm "
          f"{np.std(roc_data[run_ident + '_ligand']['aucs'])}")

# analyse failed names dict
print("Analysis for tetrahedrals")
for run_id, samples in failed_names_dict.items():
    samples = np.array(samples)

    # Extracting metals, spins, and ligands
    metals = np.array([s.split('_')[1] if s != "dummy" else "dummy" for s in samples])
    spins = np.array([int(s.split('_')[s.split('_').index('spin') + 1]) if s != "dummy" else None for s in samples])
    ligands = [s.split('_')[s.split('_').index('ligstr') + 1:] if s != "dummy" else [] for s in samples]

    # Count "dummy" entries
    dummy_count = np.sum(metals == "dummy")

    # Count most frequent values
    metal_counter = Counter(metals[metals != "dummy"])
    spin_counter = Counter(spins[spins != None])
    ligand_counter = Counter(np.concatenate(ligands))
    # Get top 3 most frequent items
    top_metals = metal_counter.most_common(5)
    top_spins = spin_counter.most_common(5)
    top_ligands = ligand_counter.most_common(5)
    # Get bottom 3 (least frequent) metals and ligands
    bottom_metals = metal_counter.most_common()[-3:][::-1]
    bottom_ligands = ligand_counter.most_common()[-3:][::-1]

    # Print results
    print(f"\n=== Analysis for {run_id} ===")
    print(f"Total dummy entries: {dummy_count}")
    print(f"Top 3 most frequent metals: {top_metals}")
    print(f"Top 3 most frequent spin numbers: {top_spins}")
    print(f"Top 3 most frequent ligands: {top_ligands}")
    print(f"Bottom 3 least frequent metals: {bottom_metals}")
    print(f"Bottom 3 least frequent ligands: {bottom_ligands}")

metals = np.array([s.split('_')[1] if s != "dummy" else "dummy" for s in target_names])
spins = np.array([int(s.split('_')[s.split('_').index('spin') + 1]) if s != "dummy" else None for s in target_names])
ligands = [s.split('_')[s.split('_').index('ligstr') + 1:] if s != "dummy" else [] for s in target_names]

# Count "dummy" entries
dummy_count = np.sum(metals == "dummy")

# Count most frequent values
metal_counter = Counter(metals[metals != "dummy"])
ligand_counter = Counter(np.concatenate(ligands))
# Get top 3 most frequent items
rarest_metals = metal_counter.most_common()[-10:][::-1]
rarest_ligands = ligand_counter.most_common()[-10:][::-1]
common_metals = metal_counter.most_common(10)
common_ligands = ligand_counter.most_common(10)

print("==Analysis for full ds==")
print("rarest metals: ", rarest_metals)
print("rarest ligands: ", rarest_ligands)
print("common metals: ", common_metals)
print("common ligands: ", common_ligands)

print_table(acc_dict, "Nested 5-fold CV grouped by complex")
print_table(ligand_acc_dict, "Ligand-stratified 5-fold CV")
