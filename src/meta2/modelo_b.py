# -*- coding: utf-8 -*-


import tensorflow as tf
from tensorflow.keras import layers, models


IMG_SIZE = (128, 128)


def construir_modelo_b(
    num_classes,
    taxa_aprendizagem=0.001,
    dropout=0.5
):
    modelo = models.Sequential(
        [
            layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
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

            layers.Dense(128,activation="relu"),
            layers.Dropout(dropout),

            layers.Dense(num_classes,activation="softmax")
        ],
        name="Modelo_B"
    )

    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=taxa_aprendizagem
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return modelo


if __name__ == "__main__":
    tf.keras.utils.set_random_seed(42)

    modelo = construir_modelo_b(
        num_classes=24,
        taxa_aprendizagem=0.001,
        dropout=0.5
    )

    modelo.summary()

    print("\nModelo construído com sucesso.")
    print("Forma da entrada:", modelo.input_shape)
    print("Forma da saída:", modelo.output_shape)
    print("Número total de parâmetros:", modelo.count_params())
    print("\nNão foi realizado nenhum treino.")