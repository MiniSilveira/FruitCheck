# -*- coding: utf-8 -*-
"""
Created on Wed Oct  7 19:01:04 2026

@author: minis
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from tensorflow.keras import layers, models


IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

diretoria = Path("../data/Fruit And Vegetable Diseases Dataset")
divisoes = Path("../data/splits")

train_df = pd.read_csv(divisoes / "train.csv")
val_df = pd.read_csv(divisoes / "val.csv")
test_df = pd.read_csv(divisoes / "test.csv")

class_names = sorted(train_df["class"].unique())
class_to_id = {
    nome: indice
    for indice, nome in enumerate(class_names)
}
num_classes = len(class_names)

print("Número de classes:", num_classes)
print("Imagens de treino:", len(train_df))
print("Imagens de validação:", len(val_df))
print("Imagens de teste:", len(test_df))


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

def criar_dataset(df, baralhar=False):
    caminhos = df["path"].tolist()

    rotulos = [
        class_to_id[classe]
        for classe in df["class"]
    ]

    dataset = tf.data.Dataset.from_tensor_slices(
        (caminhos, rotulos)
    )

    if baralhar:
        dataset = dataset.shuffle(
            buffer_size=len(caminhos),
            seed=SEED
        )

    return (
        dataset
        .map(
            carregar_imagem,
            num_parallel_calls=AUTOTUNE
        )
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )


train_ds = criar_dataset(train_df, baralhar=True)
val_ds = criar_dataset(val_df)
test_ds = criar_dataset(test_df)


model_b = models.Sequential(
    [
        layers.Input(shape=(128, 128, 3)),

        layers.Conv2D(32,(3, 3),activation="relu",padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(64,(3, 3),activation="relu",padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(128,(3, 3),activation="relu",padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(256,(3, 3),activation="relu",padding="same"),
        layers.MaxPooling2D(),

        layers.GlobalAveragePooling2D(),

        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(num_classes, activation="softmax")
    ],
    name="Modelo_B"
)

model_b.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model_b.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6
    )
]

history_b = model_b.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,
    callbacks=callbacks
)

test_loss, test_acc = model_b.evaluate(test_ds)

print("\nResultados no conjunto de teste:")
print("Test loss:", test_loss)
print("Test accuracy:", test_acc)

model_b.save(
    diretoria / "modelo_b.keras"
)

np.save(
    diretoria/ "history_b.npy",
    np.array(
        [history_b.history],
        dtype=object
    )
)

print("\nModelo guardado em modelo_b.keras")
print("Histórico guardado em history_b.npy")