import time
from functools import lru_cache

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from mealpy import AOA, GA, GWO, PSO, FloatVar, SCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from hybridation import HybridAOASCA
from hybrid_sca_ga import HybridSCAGA

CLASSIFIERS = ["KNN", "SVM", "MLP", "RF"]
OPTIMIZERS = ["SCA", "AOA", "Hybride AOA–SCA", "Hybride SCA–GA", "PSO", "GWO", "GA"]


class Dataset:
    def __init__(self, df):
        if "Potability" not in df.columns:
            raise ValueError("La colonne « Potability » est absente du fichier chargé.")
        self.df = df
        self.features = df.columns.drop("Potability")
        self.clean = df.dropna()
        self.incomplete = df[df.isna().any(axis=1)]
        self.id = int(pd.util.hash_pandas_object(df, index=True).sum())

    def kpis(self):
        return {
            "total": len(self.df),
            "complete": len(self.clean),
            "incomplete": len(self.incomplete),
            "nan": int(self.df.isna().sum().sum()),
        }


DS = None


def set_dataset(df):
    global DS
    DS = Dataset(df)
    return DS


def f1_fast(y, p):
    tp = np.sum((p == 1) & (y == 1))
    fp = np.sum((p == 1) & (y == 0))
    fn = np.sum((p == 0) & (y == 1))
    return float(2 * tp / (2 * tp + fp + fn)) if tp > 0 else 0.0


def all_metrics(y, p):
    tn = int(np.sum((p == 0) & (y == 0)))
    fp = int(np.sum((p == 1) & (y == 0)))
    fn = int(np.sum((p == 0) & (y == 1)))
    tp = int(np.sum((p == 1) & (y == 1)))
    return {
        "acc": (tp + tn) / len(y),
        "prec": tp / (tp + fp) if tp + fp else 0.0,
        "rec": tp / (tp + fn) if tp + fn else 0.0,
        "cm": [[tn, fp], [fn, tp]],
    }


def make_clf(name):
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=5, algorithm="brute")
    if name == "SVM":
        return SVC(kernel="rbf", random_state=42)
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    if name == "RF":
        return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    raise ValueError(name)


def make_optimizer(name, epoch, pop):
    if name == "SCA":
        return SCA.OriginalSCA(epoch=epoch, pop_size=pop)
    pop = max(pop, 10)
    if name == "AOA":
        return AOA.OriginalAOA(epoch=epoch, pop_size=pop)
    if name == "Hybride AOA–SCA":
        return HybridAOASCA(epoch=epoch, pop_size=pop)
    if name == "Hybride SCA–GA":
        return HybridSCAGA(epoch=epoch, pop_size=pop, pc=0.8, pm=0.1,
                           sigma_frac=0.1, ga_freq=5, n_elites=2, k_tournament=3)
    if name == "PSO":
        return PSO.OriginalPSO(epoch=epoch, pop_size=pop)
    if name == "GWO":
        return GWO.OriginalGWO(epoch=epoch, pop_size=pop)
    if name == "GA":
        return GA.BaseGA(epoch=epoch, pop_size=pop)
    raise ValueError(name)


@lru_cache(maxsize=512)
def run_case(data_id, test_size, epoch, pop, use_smote, seed, clf_name="KNN", opt_name="SCA"):
    ds = DS
    assert ds is not None and ds.id == data_id
    X_tr, X_te, y_tr, y_te = train_test_split(
        ds.clean[ds.features], ds.clean["Potability"],
        test_size=test_size, stratify=ds.clean["Potability"], random_state=42,
    )
    sc = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)

    if use_smote:
        X_fit, y_fit = SMOTE(random_state=42).fit_resample(X_tr_s, y_tr)
    else:
        X_fit, y_fit = X_tr_s, y_tr
    clf = make_clf(clf_name).fit(X_fit, y_fit)

    X_nan = np.vstack([X_te_s, sc.transform(ds.incomplete[ds.features])])
    y_nan = np.concatenate([y_te.values, ds.incomplete["Potability"].values])
    rows, cols = np.where(np.isnan(X_nan))
    lb = X_tr_s.min(axis=0)[cols]
    ub = X_tr_s.max(axis=0)[cols]

    out = {
        "N": len(rows),
        "n_test_propre": len(X_te_s),
        "n_test_total": len(X_nan),
        "F1 sans NaN": f1_fast(y_te.values, clf.predict(X_te_s)),
        "acc majoritaire": float(max(y_nan.mean(), 1 - y_nan.mean())),
    }
    for strat in ["mean", "median"]:
        imp = SimpleImputer(strategy=strat).fit(X_tr_s)
        pred = clf.predict(imp.transform(X_nan))
        out[f"F1 {strat}"] = f1_fast(y_nan, pred)
        out[f"met {strat}"] = all_metrics(y_nan, pred)

    def obj_func(solution):
        X_imp = X_nan.copy()
        X_imp[rows, cols] = solution
        return f1_fast(y_nan, clf.predict(X_imp))

    problem = {
        "obj_func": obj_func,
        "bounds": FloatVar(lb=lb.tolist(), ub=ub.tolist()),
        "minmax": "max",
        "log_to": None,
    }
    model = make_optimizer(opt_name, epoch, pop)
    t0 = time.perf_counter()
    g = model.solve(problem, seed=seed)
    out["Temps SCA (s)"] = time.perf_counter() - t0
    out["F1 SCA"] = float(g.target.fitness)
    X_best = X_nan.copy()
    X_best[rows, cols] = np.asarray(g.solution)
    out["met sca"] = all_metrics(y_nan, clf.predict(X_best))
    out["dF1 vs mean"] = 100 * (out["F1 SCA"] - out["F1 mean"])
    out["dF1 vs median"] = 100 * (out["F1 SCA"] - out["F1 median"])
    out["curve"] = [float(x) for x in model.history.list_global_best_fit]
    return out


def run_multi(test_size, epoch, pop, use_smote, seed, n_seeds, clf_name="KNN", opt_name="SCA"):
    runs = [run_case(DS.id, test_size, epoch, pop, use_smote, seed + i, clf_name, opt_name)
            for i in range(n_seeds)]
    sd = (lambda a: float(np.std(a, ddof=1))) if n_seeds > 1 else (lambda a: 0.0)
    f1 = [r["F1 SCA"] for r in runs]
    dm = [r["dF1 vs mean"] for r in runs]
    dd = [r["dF1 vs median"] for r in runs]
    keys = ["N", "n_test_propre", "n_test_total", "F1 sans NaN", "F1 mean", "F1 median",
            "acc majoritaire", "met mean", "met median"]
    base = {k: runs[0][k] for k in keys}
    ms = [r["met sca"] for r in runs]
    base["met sca"] = {
        "acc": float(np.mean([x["acc"] for x in ms])),
        "acc std": sd([x["acc"] for x in ms]),
        "prec": float(np.mean([x["prec"] for x in ms])),
        "rec": float(np.mean([x["rec"] for x in ms])),
        "cm": np.mean([x["cm"] for x in ms], axis=0).tolist(),
    }
    base.update({
        "F1 SCA": float(np.mean(f1)), "F1 SCA std": sd(f1),
        "dF1 vs mean": float(np.mean(dm)), "dF1 vs mean std": sd(dm),
        "dF1 vs median": float(np.mean(dd)), "dF1 vs median std": sd(dd),
        "Temps SCA (s)": round(sum(r["Temps SCA (s)"] for r in runs), 1),
        "curve": np.mean([r["curve"] for r in runs], axis=0).tolist(),
        "n_seeds": n_seeds,
    })
    return base


@lru_cache(maxsize=64)
def split_smote_counts(data_id, test_size):
    ds = DS
    X_tr, X_te, y_tr, _ = train_test_split(
        ds.clean[ds.features], ds.clean["Potability"],
        test_size=test_size, stratify=ds.clean["Potability"], random_state=42,
    )
    X_tr_s = StandardScaler().fit(X_tr).transform(X_tr)
    _, y_bal = SMOTE(random_state=42).fit_resample(X_tr_s, y_tr)
    count = lambda s: {int(k): int(v) for k, v in pd.Series(s).value_counts().sort_index().items()}
    return {"n_train": len(X_tr), "n_test": len(X_te),
            "n_incomplete": len(ds.incomplete),
            "n_clean": len(ds.clean),
            "before": count(y_tr), "after": count(y_bal)}
