import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

import core

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

CSV_PATH = Path(__file__).parent / "water_potability.csv"
if CSV_PATH.exists():
    core.set_dataset(pd.read_csv(CSV_PATH))

JOBS = {}
EXEC = ThreadPoolExecutor(max_workers=1)
LOCK = threading.Lock()

CASES = {"A : déséquilibré": False, "B : SMOTE": True}
SPLITS = {0.2, 0.3, 0.4, 0.5}


def clean_json(o):
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean_json(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    return o


def parse(p):
    out = {
        "epoch": int(p.get("epoch", 5)),
        "pop": int(p.get("pop", 10)),
        "n_seeds": int(p.get("n_seeds", 1)),
        "seed": int(p.get("seed", 42)),
    }
    if not (5 <= out["epoch"] <= 200 and 5 <= out["pop"] <= 50
            and 1 <= out["n_seeds"] <= 5 and 0 <= out["seed"] <= 999):
        raise ValueError("Paramètres hors limites.")
    if "test_size" in p:
        out["test_size"] = float(p["test_size"])
        if out["test_size"] not in SPLITS:
            raise ValueError("Part de test invalide.")
    return out


def job_ab(p, upd):
    q = parse(p)
    res = {}
    for i, (name, sm) in enumerate(CASES.items()):
        upd(i / len(CASES), name)
        res[name] = core.run_multi(q["test_size"], q["epoch"], q["pop"], sm, q["seed"], q["n_seeds"])
    return {"results": res}


def job_split(p, upd):
    q = parse(p)
    splits = sorted(float(s) for s in p.get("splits", []))
    cases = [c for c in p.get("cases", []) if c in CASES]
    if not splits or not cases or any(s not in SPLITS for s in splits):
        raise ValueError("Sélectionnez au moins un découpage et un cas.")
    rows, total, done = [], len(splits) * len(cases), 0
    for t in splits:
        for c in cases:
            upd(done / total, f"{int(round((1-t)*100))}/{int(round(t*100))} — {c}")
            v = core.run_multi(t, q["epoch"], q["pop"], CASES[c], q["seed"], q["n_seeds"])
            rows.append({
                "Test": t, "Cas": c,
                "F1 mean": v["F1 mean"], "F1 median": v["F1 median"],
                "F1 SCA": v["F1 SCA"], "F1 SCA std": v["F1 SCA std"],
                "dF1 vs mean": v["dF1 vs mean"], "dF1 vs mean std": v["dF1 vs mean std"],
                "dF1 vs median": v["dF1 vs median"], "dF1 vs median std": v["dF1 vs median std"],
                "Temps (s)": v["Temps SCA (s)"],
                "Acc mean": v["met mean"]["acc"], "Acc median": v["met median"]["acc"],
                "Acc SCA": v["met sca"]["acc"], "Acc SCA std": v["met sca"]["acc std"],
                "Test propre": v["n_test_propre"], "Test total": v["n_test_total"],
            })
            done += 1
    return {"rows": rows}


def job_clf(p, upd):
    q = parse(p)
    clfs = [c for c in p.get("clfs", []) if c in core.CLASSIFIERS]
    cases = [c for c in p.get("cases", []) if c in CASES]
    if not clfs or not cases:
        raise ValueError("Sélectionnez au moins un classifieur et un cas.")
    rows, total, done = [], len(clfs) * len(cases), 0
    for cn in clfs:
        for c in cases:
            upd(done / total, f"{cn} — {c}")
            v = core.run_multi(q["test_size"], q["epoch"], q["pop"], CASES[c], q["seed"], q["n_seeds"], cn)
            rows.append({
                "Classifieur": cn, "Cas": c,
                "F1 sans NaN": v["F1 sans NaN"], "F1 mean": v["F1 mean"], "F1 median": v["F1 median"],
                "F1 SCA": v["F1 SCA"], "F1 SCA std": v["F1 SCA std"],
                "dF1 vs mean": v["dF1 vs mean"], "dF1 vs mean std": v["dF1 vs mean std"],
                "dF1 vs median": v["dF1 vs median"],
                "Acc SCA": v["met sca"]["acc"], "Temps (s)": v["Temps SCA (s)"],
                "cm SCA": v["met sca"]["cm"],
            })
            done += 1
    return {"rows": rows}


def job_opt(p, upd):
    q = parse(p)
    opts = [o for o in p.get("opts", []) if o in core.OPTIMIZERS]
    cases = [c for c in p.get("cases", []) if c in CASES]
    clf = p.get("clf", "KNN")
    if not opts or not cases or clf not in core.CLASSIFIERS:
        raise ValueError("Sélectionnez au moins un optimiseur et un cas.")
    pop = max(q["pop"], 10)
    rows, total, done = [], len(opts) * len(cases), 0
    for on in opts:
        for c in cases:
            upd(done / total, f"{on} — {c}")
            v = core.run_multi(q["test_size"], q["epoch"], pop, CASES[c], q["seed"], q["n_seeds"], clf, on)
            rows.append({
                "Optimiseur": on, "Cas": c,
                "F1 mean": v["F1 mean"], "F1 median": v["F1 median"],
                "F1 opt": v["F1 SCA"], "F1 opt std": v["F1 SCA std"],
                "dF1 vs mean": v["dF1 vs mean"], "dF1 vs mean std": v["dF1 vs mean std"],
                "dF1 vs median": v["dF1 vs median"],
                "Acc opt": v["met sca"]["acc"], "Temps (s)": v["Temps SCA (s)"],
                "curve": v["curve"],
            })
            done += 1
    return {"rows": rows, "pop": pop, "clf": clf}


JOB_TYPES = {"ab": job_ab, "split": job_split, "clf": job_clf, "opt": job_opt}


def submit(fn, p):
    jid = uuid.uuid4().hex
    JOBS[jid] = {"status": "running", "progress": 0.0, "message": "En attente…",
                 "result": None, "error": None}

    def upd(frac, msg=""):
        JOBS[jid].update(progress=frac, message=msg)

    def work():
        try:
            res = clean_json(fn(p, upd))
            JOBS[jid].update(result=res, progress=1.0, message="Terminé", status="done")
        except Exception as e:
            JOBS[jid].update(error=str(e), status="error")

    EXEC.submit(work)
    return jid


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/dataset")
def api_dataset():
    if core.DS is None:
        return jsonify({"loaded": False})
    return jsonify({"loaded": True, "kpis": core.DS.kpis()})


@app.post("/api/upload")
def api_upload():
    f = request.files.get("file")
    if f is None or not f.filename.lower().endswith(".csv"):
        return jsonify({"error": "Envoyez un fichier .csv."}), 400
    try:
        core.set_dataset(pd.read_csv(f))
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"loaded": True, "kpis": core.DS.kpis()})


@app.get("/api/smote")
def api_smote():
    if core.DS is None:
        return jsonify({"error": "Aucun jeu de données chargé."}), 400
    try:
        ts = float(request.args.get("test_size", 0.2))
        if ts not in SPLITS:
            raise ValueError("Part de test invalide.")
        return jsonify(clean_json(core.split_smote_counts(core.DS.id, ts)))
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.post("/api/jobs")
def api_jobs():
    if core.DS is None:
        return jsonify({"error": "Aucun jeu de données chargé."}), 400
    p = request.get_json(force=True) or {}
    fn = JOB_TYPES.get(p.get("type"))
    if fn is None:
        return jsonify({"error": "Type de job inconnu."}), 400
    try:
        parse(p)
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"job_id": submit(fn, p)})


@app.get("/api/jobs/<jid>")
def api_job(jid):
    j = JOBS.get(jid)
    if j is None:
        return jsonify({"error": "Job introuvable."}), 404
    return jsonify(j)


if __name__ == "__main__":
    app.run(debug=False, threaded=True, port=5000)
