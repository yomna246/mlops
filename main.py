"""Point d'entrée : exécute les étapes du pipeline via la ligne de commande."""

import argparse

import pandas as pd

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument(
        "--train", action="store_true", help="Entraîner et sauvegarder le modèle"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="Évaluer le modèle sauvegardé"
    )
    parser.add_argument(
        "--load", action="store_true", help="Charger le modèle sauvegardé"
    )
    parser.add_argument(
        "--predict", action="store_true", help="Prédire sur un client exemple"
    )
    parser.add_argument("--data", default="Churn_Modelling.csv", help="Chemin du CSV")
    parser.add_argument("--model", default="classifier.joblib", help="Chemin du modèle")
    args = parser.parse_args()

    if not (args.prepare or args.train or args.evaluate or args.load or args.predict):
        parser.print_help()
        return

    if args.prepare:
        x_train, x_test, _, _ = prepare_data(args.data)
        print(
            f"Données prêtes : {len(x_train)} lignes train, {len(x_test)} lignes test"
        )

    if args.train:
        x_train, _, y_train, _ = prepare_data(args.data)
        model = train_model(x_train, y_train)
        save_model(model, args.model)

    if args.load:
        model = load_model(args.model)
        print(f"Modèle chargé : {type(model).__name__} ({model.n_estimators} arbres)")

    if args.evaluate:
        _, x_test, _, y_test = prepare_data(args.data)
        model = load_model(args.model)
        evaluate_model(model, x_test, y_test)

    if args.predict:
        model = load_model(args.model)
        client = pd.DataFrame(
            [[850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]],
            columns=model.feature_names_in_,
        )
        result = model.predict(client)[0]
        print(
            "Client susceptible de partir (Exited = 1)"
            if result == 1
            else "Client susceptible de rester (Exited = 0)"
        )


if __name__ == "__main__":
    main()
