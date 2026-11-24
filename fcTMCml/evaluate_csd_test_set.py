"""
Evaluate the SSE regression models on the external CSD test set (data/csd_test/).

The test set contains 38 CSD complexes that were not part of the training data and stay tetrahedral in the
high- and low-spin state. The models are trained on the full regression set (data/thd_sse_prediction.csv)
with the same features, feature selection and hyperparameters as in sse_regression_krr.py and
sse_regression_NN.py:
  - features as in featurization.py (LS geometry), z-scores fitted on the training set
  - top 10 feature groups from the cached permutation importances (feature_selection.py)
  - KRR hyperparameters tuned exactly as in sse_regression_krr.py (same space, 80/20 split and seeds on the
    selected training features), NN hyperparameters as hard-coded in sse_regression_NN.py

Run from the repository root after featurization.py, feature_selection.py and sse_regression_krr.py:
    python3 fcTMCml/evaluate_csd_test_set.py
Writes results/csd_test_set/predictions.csv and results/csd_test_set/scores.csv
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from hyperopt import Trials, fmin, hp, space_eval, tpe
from sklearn import metrics
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping

from fcTMCml.constants import raw_data_dir, cache_dir
from fcTMCml.feature_selection import select_features_permutation_importance
from fcTMCml.featurizer.CFF import CrystalFieldFeatures
from fcTMCml.featurizer.MCDLF import MCDLF
from fcTMCml.featurizer.RAC import RAC
from fcTMCml.featurizer.mol_graph_tools import graph_from_xyz_file
from fcTMCml.sse_regression_NN import create_model, random_seed
from fcTMCml.tools import make_dir

TEST_DIR = raw_data_dir + "csd_test/"
OUT_DIR = "results/csd_test_set/"
FEATURE_SETS = ["MCDLF_regression", "MCDLF_cff_regression", "RAC_regression", "RAC_cff_regression"]

# as in sse_regression_krr.py
KRR_SPACE = {"alpha": hp.quniform("alpha", 1.0, 10.0, 0.01),
             "gamma": hp.loguniform("gamma", -12, 1),
             "kernel": hp.choice("kernel", ["rbf", "laplacian"])}
# tuned in sse_regression_NN.py (best_hp)
NN_HP = {"RAC_cff_regression": {"activation": "leaky_relu", "batch_size": 32, "dropout": 0.09, "hidden_units": (64, 64),
                                "l2_reg_1": 0.00011595695362040642, "l2_reg_2": 0.013123104253762927,
                                "learning_rate": 0.0021010869018335786},
         "RAC_regression": {"activation": "leaky_relu", "batch_size": 32, "dropout": 0.26, "hidden_units": (256, 256),
                            "l2_reg_1": 9.296436806099009e-05, "l2_reg_2": 0.044882354316428986,
                            "learning_rate": 0.0005368950264157877}}


def featurize(csv_file: str, geometry_dir: str) -> tuple:
    """Regression features as in featurization.py, without z-scores."""
    df = pd.read_csv(csv_file)
    features = {key: [] for key in FEATURE_SETS}
    for _, row in df.iterrows():
        xyz_file_path = geometry_dir + f"metal_{row['metal']}_ox_{int(row['ox'])}_spin_{int(row['ls.spin'])}_ligstr_{row['ligstr']}.xyz"
        ligand_list = row["ligstr"].split("_")
        mcdlf = MCDLF(graph_from_xyz_file(xyz_file_path), oxidation_state=int(row['ox']), ligand_list=ligand_list,
                      multiplicity=None, input_file=xyz_file_path)
        cff = CrystalFieldFeatures(row["metal"], int(row['ox']), [int(row['ls.spin']), int(row['hs.spin'])],
                                   geometryA='tetrahedral', geometryB='tetrahedral')
        rac = RAC(graph_from_xyz_file(xyz_file_path), int(row['ox']), ligand_list=ligand_list)
        features["MCDLF_regression"] += [mcdlf.get_regression_features()]
        features["MCDLF_cff_regression"] += [mcdlf.get_regression_features(additional_featurizer=[cff])]
        features["RAC_regression"] += [rac.get_regression_features()]
        features["RAC_cff_regression"] += [rac.get_regression_features(additional_featurizer=[cff])]
    names = {"MCDLF_regression": mcdlf.get_regression_feature_names(),
             "MCDLF_cff_regression": mcdlf.get_regression_feature_names(additional_featurizer=[cff]),
             "RAC_regression": rac.get_regression_feature_names(),
             "RAC_cff_regression": rac.get_regression_feature_names(additional_featurizer=[cff])}
    groups = {"MCDLF_regression": mcdlf.get_regression_feature_groups(),
              "MCDLF_cff_regression": mcdlf.get_regression_feature_groups(additional_featurizer=[cff]),
              "RAC_regression": rac.get_regression_feature_groups(),
              "RAC_cff_regression": rac.get_regression_feature_groups(additional_featurizer=[cff])}
    features = {key: np.array(value, dtype=float) for key, value in features.items()}
    return df, features, names, groups


def tune_krr(X: np.ndarray, y: np.ndarray) -> dict:
    """KRR hyperparameters as in sse_regression_krr.py: TPE on an 80/20 split (seed 128), MSE objective."""
    X_train, X_val, y_train, y_val = train_test_split(X, y.reshape(-1, 1), test_size=0.2, random_state=128)

    def objective(params):
        model = KernelRidge(alpha=params["alpha"], gamma=params["gamma"], kernel=params["kernel"]).fit(X_train, y_train)
        return metrics.mean_squared_error(y_val, model.predict(X_val))

    best = fmin(objective, KRR_SPACE, algo=tpe.suggest, trials=Trials(), max_evals=100,
                rstate=np.random.default_rng(128), show_progressbar=False)
    return space_eval(KRR_SPACE, best)


def train_nn(params: dict, X: np.ndarray, y: np.ndarray):
    """Final NN as in training() / data() of sse_regression_NN.py; returns a predict function."""
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=random_seed)
    scaler_y = StandardScaler()
    y_train = scaler_y.fit_transform(y_train.reshape(-1, 1))
    y_val = scaler_y.transform(y_val.reshape(-1, 1))
    scaler_X = StandardScaler()
    X_train = scaler_X.fit_transform(X_train)
    X_val = scaler_X.transform(X_val)
    tf.keras.utils.set_random_seed(random_seed)
    model = create_model(params)
    es = EarlyStopping(monitor='val_loss', mode='auto', verbose=0, patience=20, restore_best_weights=True)
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=150, batch_size=params['batch_size'], verbose=0,
              callbacks=[es], shuffle=True)
    return lambda X_new: scaler_y.inverse_transform(model.predict(scaler_X.transform(X_new), verbose=0)).ravel()


def scores(y: np.ndarray, pred: np.ndarray) -> dict:
    return {"MAE": metrics.mean_absolute_error(y, pred), "RMSE": np.sqrt(metrics.mean_squared_error(y, pred)),
            "R2": metrics.r2_score(y, pred)}


if __name__ == "__main__":
    make_dir(OUT_DIR)
    train_df, train_features, names, groups = featurize(raw_data_dir + "thd_sse_prediction.csv", raw_data_dir + "geometries/")
    test_df, test_features, _, _ = featurize(TEST_DIR + "csd_test_sse.csv", TEST_DIR + "geometries/")
    y_train = train_df["b3lyp.sse (kcal/mol)"].to_numpy()
    y_test = test_df["b3lyp.sse (kcal/mol)"].to_numpy()

    predictions = test_df[["refcode", "metal", "ox", "ligstr", "b3lyp.sse (kcal/mol)"]].copy()
    results = []
    for key in FEATURE_SETS:
        z_scores = StandardScaler()
        X_train = z_scores.fit_transform(train_features[key])
        X_test = z_scores.transform(test_features[key])
        *_, indices = select_features_permutation_importance(
            X_train, y_train, run_ident=key, cache_dir=cache_dir,
            permutation_importance_subdir="regression_permutation_importances_mean/",
            feature_names=np.array(names[key]), feature_groups=np.array(groups[key]), init_run=False)
        X_train, X_test = X_train[:, indices], X_test[:, indices]

        krr_hp = tune_krr(X_train, y_train)
        print(key, "KRR hyperparameters:", krr_hp)
        models = {"KRR": KernelRidge(**krr_hp).fit(X_train, y_train).predict}
        if key in NN_HP:
            models["NN"] = train_nn(NN_HP[key], X_train, y_train)
        for model_name, predict in models.items():
            pred = np.ravel(predict(X_test))
            predictions[f"{key} {model_name}"] = pred
            results += [{"feature set": key, "model": model_name, **scores(y_test, pred), "n": len(y_test)}]

    predictions.to_csv(OUT_DIR + "predictions.csv", index=False)
    results = pd.DataFrame(results)
    results.to_csv(OUT_DIR + "scores.csv", index=False)
    print(f"\nExternal CSD test set ({len(y_test)} complexes), kcal/mol")
    print(results.round(2).to_string(index=False))
