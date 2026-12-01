# -*- coding: utf-8 -*-


from pathlib import Path

import pandas as pd
import tensorflow as tf


PROJECT_DIR = Path(__file__).resolve().parents[2]
DIVISOES = PROJECT_DIR / "data" / "splits_meta2"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE


def carregar_treino_validacao():
    treino_df = pd.read_csv(DIVISOES / "train.csv")
    validacao_df = pd.read_csv(DIVISOES / "val.csv")

    for nome, df in [
        ("treino", treino_df),
        ("validacao", validacao_df)
    ]:
        if not {"path", "class"}.issubset(df.columns):
            raise ValueError(f"Faltam colunas obrigatórias no conjunto {nome}.")

        if df.empty or df[["path", "class"]].isna().any().any():
            raise ValueError(f"Conjunto {nome} vazio ou com valores em falta.")

    class_names = sorted(treino_df["class"].unique())

    if set(validacao_df["class"]) != set(class_names):
        raise ValueError("As classes de treino e validação não coincidem.")

    return treino_df, validacao_df, class_names


def carregar_imagem(caminho, rotulo, num_classes):
    imagem = tf.io.read_file(caminho)

    imagem = tf.image.decode_image(
        imagem,
        channels=3,
        expand_animations=False
    )

    imagem.set_shape([None, None, 3])
    imagem = tf.image.resize(imagem, IMG_SIZE)
    imagem = tf.cast(imagem, tf.float32) / 255.0

    rotulo = tf.one_hot(rotulo, num_classes)

    return imagem, rotulo


def criar_dataset(
    df,
    class_names,
    baralhar=False,
    batch_size=BATCH_SIZE
):
    class_to_id = {
        nome: indice
        for indice, nome in enumerate(class_names)
    }

    desconhecidas = set(df["class"]) - set(class_names)

    if desconhecidas:
        raise ValueError(f"Classes desconhecidas: {desconhecidas}")

    caminhos = [
        str(
            (
                PROJECT_DIR /
                Path(str(caminho).replace("\\", "/"))
            ).resolve()
        )
        for caminho in df["path"]
    ]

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
            seed=SEED,
            reshuffle_each_iteration=True
        )

    num_classes = len(class_names)

    dataset = dataset.map(
        lambda caminho, rotulo: carregar_imagem(
            caminho,
            rotulo,
            num_classes
        ),
        num_parallel_calls=AUTOTUNE
    )

    return (
        dataset
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )


if __name__ == "__main__":
    treino_df, validacao_df, class_names = (
        carregar_treino_validacao()
    )

    treino_ds = criar_dataset(
        treino_df,
        class_names,
        baralhar=True
    )

    validacao_ds = criar_dataset(
        validacao_df,
        class_names
    )

    print("\nNúmero de classes:", len(class_names))
    print("Imagens de treino:", len(treino_df))
    print("Imagens de validação:", len(validacao_df))

    for nome, dataset in [
        ("treino", treino_ds),
        ("validacao", validacao_ds)
    ]:
        imagens, rotulos = next(iter(dataset))

        print(f"\n--- Primeiro batch de {nome} ---")
        print("Dimensão das imagens:", imagens.shape)
        print("Dimensão dos rótulos:", rotulos.shape)
        print("Tipo das imagens:", imagens.dtype.name)
        print("Píxel mínimo:", float(tf.reduce_min(imagens)))
        print("Píxel máximo:", float(tf.reduce_max(imagens)))
        print(
            "Soma dos primeiros cinco rótulos:",
            tf.reduce_sum(rotulos[:5], axis=1).numpy()
        )

    print("\nCarregamento dos primeiros batches concluído.")
    print("Não foi realizado nenhum treino.")
    print("O conjunto de teste não foi carregado.")