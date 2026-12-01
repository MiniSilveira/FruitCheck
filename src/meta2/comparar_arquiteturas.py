# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 15:59:09 2026

@author: minis
"""

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

PROJECT_DIR = Path(__file__).resolve().parents[2]
CARAC = PROJECT_DIR / "data" / "caracteristicas"
SAIDA = PROJECT_DIR / "resultados"

ARQUITETURAS = ["mobilenetv2", "efficientnetb0"]
SEMENTES = [1, 2, 3]
UNIDADES = 256
DROPOUT = 0.3
LEARNING_RATE = 1e-3
EPOCAS = 40
LOTE = 64


def construir(entrada, num_classes):
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(entrada,)),
        tf.keras.layers.Dense(UNIDADES, activation="relu"),
        tf.keras.layers.Dropout(DROPOUT),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])


def main():
    y_treino = np.load(CARAC / "treino_y.npy")
    y_val = np.load(CARAC / "validacao_y.npy")
    num_classes = int(y_treino.max()) + 1

    linhas = []
    for arq in ARQUITETURAS:
        X_treino = np.load(CARAC / f"{arq}_treino_X.npy")
        X_val = np.load(CARAC / f"{arq}_validacao_X.npy")

        for semente in SEMENTES:
            tf.keras.utils.set_random_seed(semente)
            modelo = construir(X_treino.shape[1], num_classes)
            modelo.compile(
                optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
                loss="sparse_categorical_crossentropy",
            )
            paragem = tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            )
            hist = modelo.fit(
                X_treino, y_treino,
                validation_data=(X_val, y_val),
                epochs=EPOCAS, batch_size=LOTE,
                callbacks=[paragem], verbose=0,
            )
            previsao = modelo.predict(X_val, verbose=0).argmax(axis=1)

            linhas.append({
                "arquitetura": arq,
                "semente": semente,
                "epocas": len(hist.history["loss"]),
                "accuracy_val": accuracy_score(y_val, previsao),
                "f1_macro_val": f1_score(y_val, previsao, average="macro"),
            })
            print(linhas[-1])

    resultados = pd.DataFrame(linhas)
    resumo = resultados.groupby("arquitetura")[
        ["accuracy_val", "f1_macro_val"]
    ].agg(["mean", "std"])
    print("\n", resumo.round(4).to_string())

    SAIDA.mkdir(exist_ok=True)
    resultados.to_csv(SAIDA / "comparacao_arquiteturas.csv", index=False)


if __name__ == "__main__":
    main()