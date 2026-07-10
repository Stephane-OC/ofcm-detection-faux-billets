"""
Application de prédiction ONCFM - Détection automatique de faux billets

Utilisation CSV :
    python application_detection_billets.py --csv data/billets_production.csv

Utilisation avec valeurs :
    python application_detection_billets.py --diagonal 172.09 --height_left 103.95 --height_right 103.73 --margin_low 4.39 --margin_up 3.09 --length 113.19
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


DEFAULT_MODEL_PATH = "modele_detection_faux_billets.joblib"


def charger_modele(chemin_modele=DEFAULT_MODEL_PATH):
    """Charge le modèle sauvegardé avec ses métadonnées."""
    bundle = joblib.load(chemin_modele)
    return bundle["model"], bundle["features"], bundle.get("target_encoding", {0: "vrai_billet", 1: "faux_billet"})


def predire_dataframe(df, chemin_modele=DEFAULT_MODEL_PATH):
    """Prédit la nature de plusieurs billets contenus dans un DataFrame."""
    modele, features, target_encoding = charger_modele(chemin_modele)

    colonnes_manquantes = [col for col in features if col not in df.columns]
    if colonnes_manquantes:
        raise ValueError(f"Colonnes manquantes dans le fichier : {colonnes_manquantes}")

    predictions = modele.predict(df[features])
    probabilites = modele.predict_proba(df[features])[:, 1]

    resultats = df.copy()
    resultats["prediction_binaire"] = predictions
    resultats["prediction_libelle"] = [target_encoding[int(pred)] for pred in predictions]
    resultats["probabilite_faux_billet"] = np.round(probabilites, 4)

    return resultats


def predire_fichier(chemin_csv, chemin_modele=DEFAULT_MODEL_PATH, sortie=None):
    """Prédit la nature des billets depuis un fichier CSV."""
    df = pd.read_csv(chemin_csv)
    resultats = predire_dataframe(df, chemin_modele=chemin_modele)

    if sortie:
        resultats.to_csv(sortie, index=False, encoding="utf-8-sig")

    return resultats


def predire_valeurs(args, chemin_modele=DEFAULT_MODEL_PATH):
    """Prédit la nature d'un billet à partir de valeurs géométriques saisies."""
    modele, features, target_encoding = charger_modele(chemin_modele)

    valeurs = {
        "diagonal": args.diagonal,
        "height_left": args.height_left,
        "height_right": args.height_right,
        "margin_low": args.margin_low,
        "margin_up": args.margin_up,
        "length": args.length,
    }

    df = pd.DataFrame([valeurs], columns=features)
    prediction = int(modele.predict(df)[0])
    probabilite_faux = float(modele.predict_proba(df)[:, 1][0])

    return {
        "prediction_binaire": prediction,
        "prediction_libelle": target_encoding[prediction],
        "probabilite_faux_billet": round(probabilite_faux, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Prédiction vrai/faux billet - ONCFM")

    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Chemin du modèle joblib sauvegardé.")
    parser.add_argument("--csv", help="Chemin vers un fichier CSV de billets à prédire.")
    parser.add_argument("--output", help="Chemin du fichier CSV de sortie.")

    parser.add_argument("--diagonal", type=float, help="Diagonale du billet en mm.")
    parser.add_argument("--height_left", type=float, help="Hauteur gauche du billet en mm.")
    parser.add_argument("--height_right", type=float, help="Hauteur droite du billet en mm.")
    parser.add_argument("--margin_low", type=float, help="Marge basse du billet en mm.")
    parser.add_argument("--margin_up", type=float, help="Marge haute du billet en mm.")
    parser.add_argument("--length", type=float, help="Longueur du billet en mm.")

    args = parser.parse_args()

    if args.csv:
        resultats = predire_fichier(args.csv, chemin_modele=args.model, sortie=args.output)
        print(resultats.to_string(index=False))
        return

    champs_valeurs = [
        args.diagonal,
        args.height_left,
        args.height_right,
        args.margin_low,
        args.margin_up,
        args.length,
    ]

    if all(valeur is not None for valeur in champs_valeurs):
        resultat = predire_valeurs(args, chemin_modele=args.model)
        print(resultat)
        return

    parser.error("Indique soit --csv, soit les 6 valeurs géométriques du billet.")


if __name__ == "__main__":
    main()
