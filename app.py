from flask import Flask, render_template, request
import io
import os
import numpy as np
import pandas as pd
import urllib.request

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)

URL_DATASET = "https://gist.githubusercontent.com/n00402948/014e33ec36da6f64f5c724f7bb98ce65/raw/bfdcea9f05be70b24d1be2c70dc19e278ae6e0e0/gistfile1.txt"

CACHE_PATH = "alimentos_cache.csv"

COLUMNAS = [
    "color_R",
    "color_G",
    "color_B",
    "textura",
    "brillo",
    "redondez",
    "etiqueta"
]

DATOS_RESPALDO = {
    "manzana": [
        [220,50,40,0.80,0.90,0.95],
        [215,45,38,0.70,0.85,0.90]
    ],
    "banana": [
        [230,190,20,0.60,0.95,0.88],
        [228,188,22,0.55,0.93,0.85]
    ],
    "naranja": [
        [250,80,20,0.50,0.92,0.80],
        [248,78,18,0.52,0.90,0.82]
    ]
}

def dataset_respaldo():
    filas = []

    for etiqueta, registros in DATOS_RESPALDO.items():
        for r in registros:
            filas.append(r + [etiqueta])

    return pd.DataFrame(filas, columns=COLUMNAS)

def descargar_dataset():
    try:
        with urllib.request.urlopen(URL_DATASET, timeout=10) as resp:
            contenido = resp.read().decode("utf-8")

        df = pd.read_csv(io.StringIO(contenido))
        df.to_csv(CACHE_PATH, index=False)

        return df

    except:
        if os.path.exists(CACHE_PATH):
            return pd.read_csv(CACHE_PATH)

        return dataset_respaldo()

def entrenar_modelo():

    df = descargar_dataset()

    X = df.drop(columns=["etiqueta"]).values.astype(float)
    y = df["etiqueta"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    modelos = {
        "KNN": KNeighborsClassifier(n_neighbors=3),
        "Arbol": DecisionTreeClassifier(max_depth=5, random_state=42),
        "NaiveBayes": GaussianNB()
    }

    mejor_modelo = None
    mejor_acc = 0

    for modelo in modelos.values():

        modelo.fit(X_train, y_train)

        pred = modelo.predict(X_test)

        acc = accuracy_score(y_test, pred)

        if acc > mejor_acc:
            mejor_acc = acc
            mejor_modelo = modelo

    return mejor_modelo

modelo = entrenar_modelo()

@app.route("/")
def inicio():
    return render_template("index.html")

@app.route("/predecir", methods=["POST"])
def predecir():

    datos = [
        float(request.form["r"]),
        float(request.form["g"]),
        float(request.form["b"]),
        float(request.form["textura"]),
        float(request.form["brillo"]),
        float(request.form["redondez"])
    ]

    resultado = modelo.predict(np.array([datos]))[0]

    return render_template(
        "index.html",
        resultado=resultado
    )

if __name__ == "__main__":
    app.run(debug=True)