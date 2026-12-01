import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def prepare_data(path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """Charge le CSV, prétraite les données et les sépare en train/test.

    Args:
        path: chemin du fichier CSV.
        test_size: part des données réservée au test.
        random_state: graine pour un découpage reproductible.

    Returns:
        x_train, x_test, y_train, y_test
    """
    df = pd.read_csv(path)

    # Encodage de la colonne Gender (texte -> 0/1)
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])

    # Suppression des colonnes inutiles pour la prédiction
    df = df.drop(columns=["Surname", "Geography", "RowNumber", "CustomerId"])

    # Séparation features / cible
    x = df.drop(columns=["Exited"])
    y = df["Exited"]

    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un Random Forest et retourne le modèle entraîné."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle : retourne accuracy, matrice de confusion et rapport."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"Accuracy : {accuracy * 100:.2f} %")
    print("Matrice de confusion :")
    print(matrix)
    print(report)
    return accuracy, matrix, report


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle sur disque avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    return joblib.load(path)

def predict(model, features):
    """Effectue une prédiction pour un client."""
    client = pd.DataFrame([features])
    client = client[model.feature_names_in_]
    result = model.predict(client)[0]
    return int(result)
