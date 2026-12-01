import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_DIR = Path(__file__).resolve().parents[2]
DIV2 = PROJECT_DIR / "data" / "splits_meta2"
DIV3 = PROJECT_DIR / "data" / "splits_meta3"
SAIDA = PROJECT_DIR / "data" / "caracteristicas"

TAMANHO = 224
LOTE = 64
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE

ARQUITETURAS = {
    "mobilenetv2": (
        tf.keras.applications.MobileNetV2,
        tf.keras.applications.mobilenet_v2.preprocess_input,
    ),
    "efficientnetb0": (
        tf.keras.applications.EfficientNetB0,
        tf.keras.applications.efficientnet.preprocess_input,
    ),
}


def caminho_absoluto(caminho):
    return PROJECT_DIR / Path(str(caminho).replace("\\", "/"))


def carregar(caminho, copia, preprocessar):
    imagem = tf.io.read_file(caminho)
    imagem = tf.image.decode_image(imagem, channels=3, expand_animations=False)
    imagem.set_shape([None, None, 3])
    imagem = tf.cast(imagem, tf.float32)

    def aumentar():
        x = tf.image.resize(imagem, (256, 256))
        x = tf.image.random_crop(x, (TAMANHO, TAMANHO, 3))
        x = tf.image.random_flip_left_right(x)
        x = tf.image.random_flip_up_down(x)
        x = tf.image.random_brightness(x, 40.0)
        x = tf.image.random_contrast(x, 0.8, 1.2)
        x = tf.image.random_saturation(x, 0.8, 1.2)
        return tf.clip_by_value(x, 0.0, 255.0)

    def normal():
        return tf.image.resize(imagem, (TAMANHO, TAMANHO))

    imagem = tf.cond(tf.equal(copia, 1), aumentar, normal)
    imagem.set_shape([TAMANHO, TAMANHO, 3])
    return preprocessar(imagem)


def extrair(df, modelo, preprocessar):
    caminhos = [str(caminho_absoluto(c)) for c in df["path"]]
    copias = df["copia"].astype("int32").values

    dataset = (
        tf.data.Dataset.from_tensor_slices((caminhos, copias))
        .map(
            lambda c, k: carregar(c, k, preprocessar),
            num_parallel_calls=AUTOTUNE,
        )
        .batch(LOTE)
        .prefetch(AUTOTUNE)
    )
    return modelo.predict(dataset, verbose=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arquitetura", choices=ARQUITETURAS.keys())
    parser.add_argument("--limite", type=int, default=None)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)

    construtor, preprocessar = ARQUITETURAS[args.arquitetura]
    modelo = construtor(
        include_top=False,
        weights="imagenet",
        input_shape=(TAMANHO, TAMANHO, 3),
        pooling="avg",
    )
    modelo.trainable = False
    print(f"{args.arquitetura}: {modelo.count_params():,} parâmetros")

    treino = pd.read_csv(DIV3 / "train_balanceado.csv")
    validacao = pd.read_csv(DIV2 / "val.csv")
    validacao["copia"] = 0

    classes = sorted(treino["class"].unique())
    class_to_id = {c: i for i, c in enumerate(classes)}

    if args.limite:
        amostra = treino.sample(args.limite, random_state=SEED)
        inicio = time.time()
        extrair(amostra, modelo, preprocessar)
        dur = time.time() - inicio
        print(f"\n{args.limite} imagens em {dur:.1f}s ({args.limite / dur:.1f} img/s)")
        total = len(treino) + len(validacao)
        print(f"Estimativa para {total} imagens: {total / (args.limite / dur) / 60:.1f} min")
        return

    SAIDA.mkdir(parents=True, exist_ok=True)
    with open(SAIDA / "classes.json", "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)

    for nome, df in [("treino", treino), ("validacao", validacao)]:
        destino = SAIDA / f"{args.arquitetura}_{nome}_X.npy"
        if destino.exists():
            print(f"{destino.name} já existe; a saltar.")
            continue

        inicio = time.time()
        X = extrair(df, modelo, preprocessar).astype(np.float32)
        np.save(destino, X)
        np.save(SAIDA / f"{nome}_y.npy", df["class"].map(class_to_id).values)
        print(f"{nome}: {X.shape} em {(time.time() - inicio) / 60:.1f} min")


if __name__ == "__main__":
    main()