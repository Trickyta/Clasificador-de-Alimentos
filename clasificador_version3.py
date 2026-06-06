"""
CLASIFICADOR DE ALIMENTOS – Versión 3
Dataset alojado en la nube (descargado vía URL – GitHub Raw)
"""

import io
import os
import numpy as np
import pandas as pd
import urllib.request
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

URL_DATASET = (
    "https://gist.githubusercontent.com/n00402948/014e33ec36da6f64f5c724f7bb98ce65/raw/bfdcea9f05be70b24d1be2c70dc19e278ae6e0e0/gistfile1.txt"
    
)

COLUMNAS   = ["color_R","color_G","color_B","textura","brillo","redondez","etiqueta"]
CACHE_PATH = "alimentos_cache.csv"  

DATOS_RESPALDO = {
    "manzana": ([220,50,40,0.80,0.90,0.95],[215,45,38,0.70,0.85,0.90],[225,55,42,0.75,0.88,0.92],[200,40,35,0.82,0.91,0.93],[210,48,41,0.78,0.87,0.91]),
    "banana":  ([230,190,20,0.60,0.95,0.88],[228,188,22,0.55,0.93,0.85],[235,195,18,0.62,0.96,0.87],[225,185,25,0.58,0.92,0.84],[232,192,21,0.60,0.94,0.86]),
    "naranja": ([250,80,20,0.50,0.92,0.80],[248,78,18,0.52,0.90,0.82],[252,82,22,0.48,0.93,0.79],[245,75,19,0.53,0.91,0.81],[249,79,21,0.50,0.92,0.80]),
    "brocoli": ([80,160,80,0.30,0.60,0.15],[75,155,75,0.28,0.58,0.14],[82,162,82,0.32,0.62,0.16],[78,158,78,0.29,0.59,0.15],[81,161,81,0.31,0.61,0.15]),
    "pizza":   ([240,200,170,0.20,0.70,0.30],[238,198,168,0.22,0.68,0.32],[242,202,172,0.19,0.71,0.28],[236,196,166,0.21,0.69,0.31],[241,201,171,0.20,0.70,0.30]),
    "carne":   ([200,80,60,0.40,0.65,0.20],[198,78,58,0.42,0.63,0.22],[202,82,62,0.38,0.67,0.18],[196,76,56,0.41,0.64,0.21],[201,81,61,0.39,0.66,0.20]),
}

def descargar_dataset():
    """Descarga el dataset CSV desde la URL en la nube.
    Si falla (sin conexión o URL no existe) usa dataset de respaldo."""
    print(f"\n  Intentando descargar dataset desde:\n  {URL_DATASET}")
    try:
        with urllib.request.urlopen(URL_DATASET, timeout=10) as resp:
            contenido = resp.read().decode("utf-8")
        df = pd.read_csv(io.StringIO(contenido))
        df.to_csv(CACHE_PATH, index=False)
        print(f"  ✔ Dataset descargado: {len(df)} registros → caché guardado en {CACHE_PATH}")
        return df
    except Exception as e:
        print(f"  ⚠ No se pudo descargar ({e}).")
        if os.path.exists(CACHE_PATH):
            print(f"  ✔ Usando caché local: {CACHE_PATH}")
            return pd.read_csv(CACHE_PATH)
        else:
            print("  ✔ Usando dataset de respaldo embebido.")
            return _dataset_respaldo()

def _dataset_respaldo():
    filas = []
    for etiqueta, registros in DATOS_RESPALDO.items():
        for r in registros:
            filas.append(r + [etiqueta])
    return pd.DataFrame(filas, columns=COLUMNAS)

def preparar_datos(df):
    print(f"  Clases disponibles: {sorted(df['etiqueta'].unique())}")
    X = df.drop(columns=["etiqueta"]).values.astype(float)
    y = df["etiqueta"].values
    return X, y

def entrenar_modelos(X_train, y_train):
    modelos = {
        "KNN (k=3)":          KNeighborsClassifier(n_neighbors=3),
        "Árbol de Decisión":  DecisionTreeClassifier(max_depth=5, random_state=42),
        "Naive Bayes":        GaussianNB(),
    }
    for m in modelos.values():
        m.fit(X_train, y_train)
    return modelos

def evaluar_modelos(modelos, X_test, y_test):
    print("\n" + "="*60)
    print("   RESULTADOS – VERSIÓN 3 (Dataset en la nube)")
    print("="*60)
    mejor_acc, mejor_nombre = 0, ""
    for nombre, modelo in modelos.items():
        y_pred = modelo.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)
        print(f"\n► {nombre}  |  Exactitud: {acc*100:.1f}%")
        print(classification_report(y_test, y_pred, zero_division=0))
        if acc > mejor_acc:
            mejor_acc, mejor_nombre = acc, nombre
    print(f"\n  ★ Mejor modelo: {mejor_nombre} ({mejor_acc*100:.1f}%)")
    return mejor_nombre

def predecir(modelos, mejor_nombre):
    print("\n  Ingrese características para predecir:")
    try:
        vals = [float(input(f"  {c}: ")) for c in COLUMNAS[:-1]]
        pred = modelos[mejor_nombre].predict(np.array([vals]))
        print(f"\n  ✔ Clasificado como: ► {pred[0].upper()} ◄")
    except ValueError:
        print("  ✘ Entrada inválida.")

def actualizar_dataset():
    """Re-descarga el dataset desde la nube (actualización)."""
    if os.path.exists(CACHE_PATH):
        os.remove(CACHE_PATH)
    return descargar_dataset()

def menu():
    print("\n" + "="*60)
    print("  CLASIFICADOR DE ALIMENTOS – Versión 3 (Nube)")
    print("="*60)
    print("  1. Descargar dataset y entrenar modelos")
    print("  2. Predecir un nuevo alimento")
    print("  3. Actualizar dataset desde la nube")
    print("  0. Salir")
    return input("  Seleccione una opción: ").strip()

def main():
    df = None
    modelos = None
    mejor_nombre = "KNN (k=3)"

    while True:
        op = menu()
        if op == "1":
            df = descargar_dataset()
            X, y = preparar_datos(df)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.25, random_state=42, stratify=y
            )
            modelos      = entrenar_modelos(X_train, y_train)
            mejor_nombre = evaluar_modelos(modelos, X_test, y_test)
        elif op == "2":
            if modelos is None:
                df = descargar_dataset()
                X, y = preparar_datos(df)
                X_tr, X_te, y_tr, y_te = train_test_split(X,y,test_size=0.25,random_state=42,stratify=y)
                modelos      = entrenar_modelos(X_tr, y_tr)
                mejor_nombre = evaluar_modelos(modelos, X_te, y_te)
            predecir(modelos, mejor_nombre)
        elif op == "3":
            df = actualizar_dataset()
            modelos = None
        elif op == "0":
            print("  Saliendo... ¡Hasta luego!")
            break
        else:
            print("  Opción no válida.")

if __name__ == "__main__":
    main()