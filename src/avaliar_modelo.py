# -*- coding: utf-8 -*-
"""
Created on Wed Oct  7 19:54:31 2026

@author: minis
"""

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize


IMG_SIZE = (128, 128)
BATCH_SIZE = 32

PROJECT_DIR = Path(__file__).resolve().parent.parent
divisoes = Path("../data/splits")

test_df = pd.read_csv(divisoes / "test.csv")

class_names = sorted(test_df["class"].unique())

class_to_id = {
    nome: indice
    for indice, nome in enumerate(class_names)
}

num_classes = len(class_names)


def carregar_imagem(caminho, rotulo):
    imagem = tf.io.read_file(caminho)

    imagem = tf.image.decode_image(
        imagem,
        channels=3,
        expand_animations=False
    )

    imagem.set_shape([None, None, 3])
    imagem = tf.image.resize(imagem, IMG_SIZE)
    imagem = tf.cast(imagem, tf.float32) / 255.0

    return imagem, tf.one_hot(rotulo, num_classes)


AUTOTUNE = tf.data.AUTOTUNE


def criar_dataset(df):
    caminhos = df["path"].tolist()

    rotulos = [
        class_to_id[classe]
        for classe in df["class"]
    ]

    dataset = tf.data.Dataset.from_tensor_slices(
        (caminhos, rotulos)
    )

    return (
        dataset
        .map(
            carregar_imagem,
            num_parallel_calls=AUTOTUNE
        )
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )


test_ds = criar_dataset(test_df)

model_a = tf.keras.models.load_model(
    PROJECT_DIR/ "modelo_a.keras"
)

y_true = []
y_pred = []
y_prob = []

for imagens, rotulos in test_ds:
    probabilidades = model_a.predict(
        imagens,
        verbose=0
    )

    y_true.extend(
        np.argmax(rotulos.numpy(), axis=1)
    )

    y_pred.extend(
        np.argmax(probabilidades, axis=1)
    )

    y_prob.append(probabilidades)

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.vstack(y_prob)

print("\nModelo avaliado: A")
print("Número de previsões:", len(y_pred))
print("Primeiras previsões:", y_pred[:20])

print("\nResultados por classe:\n")

relatorio = classification_report(
    y_true,
    y_pred,
    labels=range(num_classes),
    target_names=class_names,
    digits=4,
    zero_division=0,
    output_dict=True
)

tabela = pd.DataFrame(relatorio).T

print(
    tabela.loc[
        class_names,
        ["precision", "recall", "f1-score", "support"]
    ]
)

tabela.loc[
    class_names,
    ["precision", "recall", "f1-score", "support"]
].to_csv(
    PROJECT_DIR / "resultados_por_classe_modelo_a.csv",
    sep=";",
    decimal=",",
    encoding="utf-8"
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=range(num_classes)
)

np.save(
    PROJECT_DIR / "cm_modelo_a.npy",
    cm
)

specificities = []

for indice in range(num_classes):
    verdadeiro_positivo = cm[indice, indice]
    falso_positivo = cm[:, indice].sum() - verdadeiro_positivo
    falso_negativo = cm[indice, :].sum() - verdadeiro_positivo

    verdadeiro_negativo = cm.sum() - (
        verdadeiro_positivo +
        falso_positivo +
        falso_negativo
    )

    especificidade = verdadeiro_negativo / (
        verdadeiro_negativo + falso_positivo
    )

    specificities.append(especificidade)

print("\nEspecificidade por classe:")

for classe, especificidade in zip(
    class_names,
    specificities
):
    print(f"{classe}: {especificidade:.4f}")

print(
    "\nEspecificidade média macro:",
    np.mean(specificities)
)

print("\nMatriz de confusão:")
print(cm)

plt.figure(figsize=(15, 13))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("Matriz de confusão - Modelo A")
plt.colorbar()

plt.xticks(
    np.arange(num_classes),
    class_names,
    rotation=90
)

plt.yticks(
    np.arange(num_classes),
    class_names
)

plt.xlabel("Classe predita")
plt.ylabel("Classe real")
plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "matriz_confusao_modelo_a.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

y_true_bin = label_binarize(
    y_true,
    classes=range(num_classes)
)

auc_macro = roc_auc_score(
    y_true_bin,
    y_prob,
    multi_class="ovr",
    average="macro"
)

print("\nAUC macro:", auc_macro)