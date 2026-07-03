import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    LabelEncoder
)

from sklearn.pipeline import Pipeline

from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

import joblib

print("Descargando dataset...")

bank_marketing = fetch_ucirepo(id=222)

X = bank_marketing.data.features
y = bank_marketing.data.targets.squeeze()

print("\nDataset cargado correctamente.")

print("Dimensiones de X:", X.shape)
print("Dimensiones de y:", y.shape)

print("\nPrimeras filas:")

print(X.head())

df = X.copy()
df["target"] = y

print("\nInformación del dataset:")
print(df.info())

print("\nDistribución de la variable objetivo:")
print(df["target"].value_counts())

print("\nDistribución porcentual:")
print(df["target"].value_counts(normalize=True))

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\nVariables numéricas:")
print(numeric_features)

print("\nVariables categóricas:")
print(categorical_features)

target_encoder = LabelEncoder()

y_encoded = target_encoder.fit_transform(y)

print("\nClases:")

print(target_encoder.classes_)

print("\nPrimeros valores codificados:")

print(y_encoded[:10])

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numeric_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.30,
    random_state=42,
    stratify=y_encoded
)

print("\nDatos de entrenamiento:", X_train.shape)
print("Datos de prueba:", X_test.shape)

mlp_model = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    solver="adam",
    max_iter=300,
    random_state=42,
    early_stopping=True
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", mlp_model)
    ]
)

print("\nEntrenando modelo...")

pipeline.fit(X_train, y_train)

print("Entrenamiento finalizado.")

y_pred = pipeline.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

print("\nRESULTADOS")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")

print("\nReporte de clasificación:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=target_encoder.classes_
    )
)

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=target_encoder.classes_
)

plt.title("Matriz de Confusión")

plt.show()

loss_curve = pipeline.named_steps["model"].loss_curve_

plt.figure(figsize=(8,5))

plt.plot(loss_curve)

plt.xlabel("Iteración")

plt.ylabel("Loss")

plt.title("Curva de pérdida")

plt.show()

architectures = [
    (8,),
    (16,8),
    (32,16,8)
]

results = []

for architecture in architectures:

    model = MLPClassifier(
        hidden_layer_sizes=architecture,
        activation="relu",
        solver="adam",
        max_iter=300,
        random_state=42,
        early_stopping=True
    )

    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipe.fit(X_train, y_train)

    predictions = pipe.predict(X_test)

    results.append({
        "architecture": str(architecture),
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1_score": f1_score(y_test, predictions),
        "iterations": pipe.named_steps["model"].n_iter_
    })

results_df = pd.DataFrame(results)

print(results_df)

results_df.plot(
    x="architecture",
    y=["accuracy","precision","recall","f1_score"],
    kind="bar",
    figsize=(10,5)
)

plt.title("Comparación de arquitecturas")

plt.ylim(0,1)

plt.xticks(rotation=0)

plt.show()

joblib.dump(
    pipeline,
    "mlp_bank_marketing_model.joblib"
)

print("\nModelo guardado correctamente.")