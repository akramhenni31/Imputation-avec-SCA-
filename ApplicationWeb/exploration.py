import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score
from sklearn.impute import SimpleImputer
import numpy as np

df = pd.read_csv("water_potability.csv")

print(df.shape)  # attendu : (3276, 10)
print(df.isna().sum())  # NaN par colonne
print("Total NaN :", df.isna().sum().sum())
print(df["Potability"].value_counts(normalize=True))  # déséquilibre des classes
features = df.columns.drop("Potability")
clean = df.dropna()  # lignes complètes → servent à Train et Test
incomplete = df[
    df.isna().any(axis=1)
]  # lignes avec ≥ 1 NaN → injectées plus tard dans le Test

print("Lignes complètes  :", len(clean))
print("Lignes incomplètes:", len(incomplete))

X_train, X_test, y_train, y_test = train_test_split(
    clean[features],
    clean["Potability"],
    test_size=0.,
    stratify=clean["Potability"],
    random_state=42,
)

scaler = StandardScaler().fit(X_train)  # fit sur Train UNIQUEMENT
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)
# pip install imbalanced-learn
X_test_nan = np.vstack([X_test_s, scaler.transform(incomplete[features])])
y_test_nan = np.concatenate([y_test.values, incomplete["Potability"].values])

rows, cols = np.where(np.isnan(X_test_nan))
N = len(rows)
print("Taille du Test enrichi :", X_test_nan.shape)
print("N (nombre de NaN) :", N)

# Train déjà normalisé (X_train_s) : on équilibre APRÈS la normalisation
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_s, y_train)
print(pd.Series(y_train_bal).value_counts(normalize=True) * 100)
print("Avant SMOTE :", y_train.value_counts().to_dict())
print("Après SMOTE :", pd.Series(y_train_bal).value_counts().to_dict())


# Cas A : Train déséquilibré
knn_A = KNeighborsClassifier(n_neighbors=5).fit(X_train_s, y_train)
f1_init_A = f1_score(y_test, knn_A.predict(X_test_s))

# Cas B : Train équilibré (SMOTE)
knn_B = KNeighborsClassifier(n_neighbors=5).fit(X_train_bal, y_train_bal)
f1_init_B = f1_score(y_test, knn_B.predict(X_test_s))

print(f"F1 sans NaN | A : {f1_init_A:.4f} | B : {f1_init_B:.4f}")
results = {}
for strat in ["mean", "median"]:
    imp = SimpleImputer(strategy=strat).fit(X_train_s)  # fit sur Train d'origine
    X_imp = imp.transform(X_test_nan)
    results[strat] = {
        "A": f1_score(y_test_nan, knn_A.predict(X_imp)),
        "B": f1_score(y_test_nan, knn_B.predict(X_imp)),
    }

print(f"\n{'Méthode':<10}{'F1 cas A':>10}{'F1 cas B':>10}")
print(
    f"{'sans NaN':<10}{f1_init_A:>10.4f}{f1_init_B:>10.4f}   (Test réduit, non comparable directement)"
)
for strat, r in results.items():
    print(f"{strat:<10}{r['A']:>10.4f}{r['B']:>10.4f}")

lb = X_train_s.min(axis=0)[cols]
ub = X_train_s.max(axis=0)[cols]
print(lb.shape, ub.shape)  # (1434,) (1434,)


def apply_imputation(X_nan, solution, rows, cols):
    X_imp = X_nan.copy()
    X_imp[rows, cols] = solution  # solution[j] va à la case (rows[j], cols[j])
    return X_imp


def make_obj_func(knn):
    def obj_func(solution):
        X_imp = apply_imputation(X_test_nan, np.asarray(solution), rows, cols)
        return f1_score(y_test_nan, knn.predict(X_imp), average="binary")

    return obj_func


import time
from mealpy import FloatVar, SCA


def run_sca(knn, epoch=5, pop_size=30, seed=42):
    problem = {
        "obj_func": make_obj_func(knn),
        "bounds": FloatVar(lb=lb.tolist(), ub=ub.tolist()),
        "minmax": "max",  # on MAXIMISE le F1
        "log_to": None,
    }
    model = SCA.OriginalSCA(epoch=epoch, pop_size=pop_size)
    t0 = time.perf_counter()
    g_best = model.solve(problem, seed=seed)
    duree = time.perf_counter() - t0
    return g_best, model, duree


g_A, model_A, t_A = run_sca(knn_A)
g_B, model_B, t_B = run_sca(knn_B)

print(f"SCA cas A : F1 = {g_A.target.fitness:.4f} | t = {t_A:.1f} s")
print(f"SCA cas B : F1 = {g_B.target.fitness:.4f} | t = {t_B:.1f} s")
print(f"\n{'Méthode':<10}{'F1 cas A':>10}{'F1 cas B':>10}")
for strat, r in results.items():
    print(f"{strat:<10}{r['A']:>10.4f}{r['B']:>10.4f}")
print(f"{'SCA':<10}{g_A.target.fitness:>10.4f}{g_B.target.fitness:>10.4f}")

for strat, r in results.items():
    print(
        f"ΔF1 (SCA - {strat}) | A : {100*(g_A.target.fitness - r['A']):+.2f} pts"
        f" | B : {100*(g_B.target.fitness - r['B']):+.2f} pts"
    )
import matplotlib.pyplot as plt

plt.plot(model_A.history.list_global_best_fit, label="SCA - cas A (déséquilibré)")
plt.plot(model_B.history.list_global_best_fit, label="SCA - cas B (SMOTE)")
plt.axhline(results["mean"]["A"], ls="--", c="gray", label="moyenne (A)")
plt.axhline(results["median"]["A"], ls=":", c="k", label="médiane (A)")
plt.xlabel("itération t")
plt.ylabel("meilleur F1-score")
plt.title("Convergence du SCA")
plt.legend()
plt.savefig("convergence_sca.png", dpi=150, bbox_inches="tight")
plt.show()
