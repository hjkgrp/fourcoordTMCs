from __future__ import print_function
import os
import numpy as np


from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV

from sklearn.model_selection import KFold
from sklearn import metrics
from sklearn.model_selection import train_test_split

from hyperopt import hp, tpe, fmin, Trials, space_eval
from functools import partial


from fcTMCml.constants import feature_target_dir, cache_dir
from fcTMCml.tools import load_features, make_dir
from fcTMCml.feature_selection import select_features_permutation_importance


def k_folds(clf, X, y, return_clf=False, feature_names=None, feature_groups=None, run_ident=""):
    kf = KFold(n_splits=5, shuffle=True, random_state=128)
    kf.get_n_splits(X)
    mse_n = []
    mse_n_train = []
    mae_n = []
    mae_n_train = []
    r2_n = []
    r2_n_train = []
    for k, (train_index, test_index) in enumerate(kf.split(X)):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        *_, indices = select_features_permutation_importance(
            X_train, y_train, run_ident=f"{run_ident}_fold_{k}", cache_dir=cache_dir,
            permutation_importance_subdir="regression_permutation_importances_mean/",
            feature_names=feature_names, feature_groups=feature_groups, init_run=False,
            maximum_retained_features=10
        )
        X_train, X_test = X_train[:, indices], X_test[:, indices]
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test).reshape(-1, 1)
        pred_train = clf.predict(X_train).reshape(-1, 1)
        mse = metrics.mean_squared_error(y_test, pred)
        mse_train = metrics.mean_squared_error(y_train, pred_train)
        mae = metrics.mean_absolute_error(y_test, pred)
        mae_train = metrics.mean_absolute_error(y_train, pred_train)
        r2_train = metrics.r2_score(y_train, pred_train)
        r2 = metrics.r2_score(y_test, pred)
        mse_n += [mse]
        mse_n_train += [mse_train]
        mae_n += [mae]
        mae_n_train += [mae_train]
        r2_n += [r2]
        r2_n_train += [r2_train]
    stds = {"mae": np.std(mae_n), "rmse": np.std(np.sqrt(mse_n)), "r2": np.std(r2_n),
            "mae_train": np.std(mae_n_train), "rmse_train": np.std(np.sqrt(mse_n_train)),
            "r2_train": np.std(r2_n_train), "r2_train_mean": np.average(r2_n_train)}
    if return_clf:
        return np.average(mse_n), np.average(mae_n), np.average(r2_n), np.average(mse_n_train), np.average(mae_n_train), stds, clf
    return np.average(mse_n), np.average(mae_n), np.average(r2_n), np.average(mse_n_train), np.average(mae_n_train), stds


def train_krr_hyperopt(hyperparams, X_train, X_val, y_train, y_val, return_model=False) -> float:
    '''
    Train a KernelRidge model with given hyperparameters.

    Parameters
    ----------
    hyperparams: dict
        hyperparameters for KRR.
    X_train: np.array
        training data inputs
    y_train: np.array
        training data targets
    X_val: np.array
        val data inputs
    y_val: np.array
        val data targets
    return_model: bool
        if True, return model instead of MAE

    Returns
    -------
    mae: float
        mean absolute error for the RF model (return_model=False)
    krr: scikit-learn KernelRidge object
        trained KRR model (return_model=True)
    '''
    krr = KernelRidge(alpha=hyperparams["alpha"], gamma=hyperparams["gamma"], kernel=hyperparams['kernel'])
    krr.fit(X_train, y_train)
    if return_model:
        return krr
    y_pred = krr.predict(X_val)
    mse = metrics.mean_squared_error(y_val, y_pred)
    return mse


def krr_optimization(X_train: np.array, X_val: np.array, y_train: np.array, y_val: np.array, space: dict) -> dict:
    '''
    RidgeClassifier hyperparameters optimization with hyperopt.

    Parameters
    ----------
    X_train: np.array
        training data inputs
    y_train: np.array
        training data targets
    X_val: np.array
        val data inputs
    y_val: np.array
        val data targets

    Returns
    -------
    best: dict
        best hyperparameters
    '''

    objective_func = partial(train_krr_hyperopt,
                             X_train=X_train,
                             X_val=X_val,
                             y_train=y_train,
                             y_val=y_val)
    trials = Trials()
    best = fmin(objective_func,
                space,
                algo=tpe.suggest,
                trials=trials,
                max_evals=100,
                rstate=np.random.default_rng(128)
                )

    print("best_perams: ", best)
    return best


def grid_search_krr(X, y):
    # KRR
    print("\n KRR")
    alpha_n = np.logspace(-12, 0, 50)
    gamma_n = np.logspace(-12, 1, 50)
    grid = dict(alpha=alpha_n, gamma=gamma_n)
    kf = KFold(n_splits=5, shuffle=True, random_state=185)
    clf = KernelRidge(kernel='rbf')
    grid_search = GridSearchCV(estimator=clf, param_grid=grid, cv=kf, scoring='neg_mean_squared_error')
    print(X.shape, y.shape)
    grid_result = grid_search.fit(X, y)
    # means = grid_result.cv_results_['mean_test_score']
    # stds = grid_result.cv_results_['std_test_score']
    # params = grid_result.cv_results_['params']
    # for mean, stdev, param in zip(means, stds, params):
    #     print("%f & (%f) & %r \\\\" % (mean, stdev, param))
    return grid_result.best_params_


# set random seed
random_seed = 423890532
np.random.seed(random_seed)
os.environ['PYTHONHASHSEED'] = str(random_seed)


# import data
regression_in_subdir = "regression_rff_selection/"

regression_targets, feature_dict, feature_names_dict = load_features(feature_target_dir, regression_in_subdir, "regression")

make_dir(cache_dir + "regression_permutation_importances_mean/")
raw_regression_targets, raw_feature_dict, raw_feature_names_dict, raw_feature_groups_dict = load_features(feature_target_dir, "regression_raw/", "regression",
                                                                                                          load_groups=True)


#######
# KRR #
#######
space = {"alpha": hp.quniform("alpha", 1.0, 10.0, 0.01),
         "gamma": hp.loguniform("gamma", -12, 1),
         "kernel": hp.choice("kernel", ["rbf", "laplacian"])
         }
acc_dict = {}
for run_ident in feature_dict:
    X = feature_dict[run_ident]
    print("std: ", np.std(regression_targets))
    y_truth = regression_targets.reshape(-1, 1)
    X_train, X_test, y_train, y_test = train_test_split(X, y_truth, test_size=0.2, random_state=128)
    print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)
    best_hyperparams = krr_optimization(X_train, X_test, y_train, y_test, space)
    hyperparams = space_eval(space, best_hyperparams)
    print(hyperparams)
    clf = KernelRidge(**hyperparams)
    mse, mae, r2, mse_train, mae_train, stds, clf = k_folds(clf, raw_feature_dict[run_ident], raw_regression_targets, True,
                                                            feature_names=raw_feature_names_dict[run_ident],
                                                            feature_groups=raw_feature_groups_dict[run_ident], run_ident=run_ident)

    print(run_ident + " KRR (TPE): ", np.round(mae, 3), np.round(mae_train, 3), np.round(mse, 2), np.round(mse_train, 2), np.round(r2, 2))

    acc_dict[run_ident + " KRR (TPE): "] = {"mse": mse, "mse_train": mse_train, "mae": mae, "mae_train": mae_train, "r2": r2, "stds": stds}


header = f"{'Feature set':<14} {'Model':<6} {'MAE':>15} {'RMSE':>15} {'R2':>15} {'Train MAE':>15} {'Train RMSE':>15} {'Train R2':>15}"
print("\nNested 5-fold CV (mean pm std over folds), kcal/mol")
print(header)
print("-" * len(header))
for key, res in acc_dict.items():
    feature_set = key.split(" ")[0].replace("_regression", "").replace("_cff", " + CFF").replace("RAC", "RACs")
    s = res["stds"]
    print(rf"{feature_set:<14} {'KRR':<6} {res['mae']:>8.2f} $\pm$ {s['mae']:.2f} "
          rf"{np.sqrt(res['mse']):>8.2f} $\pm$ {s['rmse']:.2f} {res['r2']:>8.2f} $\pm$ {s['r2']:.2f} "
          rf"{res['mae_train']:>8.2f} $\pm$ {s['mae_train']:.2f} "
          rf"{np.sqrt(res['mse_train']):>8.2f} $\pm$ {s['rmse_train']:.2f} "
          rf"{s['r2_train_mean']:>8.2f} $\pm$ {s['r2_train']:.2f}")
