# Imputation par SCA — version Flask

    pip install -r requirements.txt
    # placer ici : water_potability.csv, hybridation.py, hybrid_sca_ga.py
    python app.py          # http://127.0.0.1:5000
    # production : gunicorn -w 1 --threads 8 app:app

Utiliser un seul worker gunicorn : les jobs et le jeu de données sont en mémoire du processus.
