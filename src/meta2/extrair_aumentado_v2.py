import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_DIR = Path(__file__).resolve().parents[2]
DIV2 = PROJECT_DIR / "data" / "splits_meta2"
DIV3 = PROJECT_DIR / "data" / "splits_meta3"
SAIDA = PROJECT_DIR / "data" / "caracteristicas_aumentadas_v2"
GRAFICOS = PROJECT_DIR / "resultados_meta3" / "graficos"

TAMANHO = 224
LOTE = 64
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE


def caminho_absoluto(caminho):
    return PROJECT_DIR / Path(str(caminho).replace("\\", "/"))


def com_probabilidade(p, funcao, x):
    y = tf.cond(tf.random.uniform([]) < p, lambda: funcao(x), lambda: x)
    return tf.ensure_shape(y, [TAMANHO, TAMANHO, 3])


def recorte_aleatorio(x):
    caixa = tf.constant([0.0, 0.0, 1.0, 1.0], shape=[1, 1, 4])
    inicio, tamanho, _ = tf.image.sample_distorted_bounding_box(
        tf.shape(x),
        bounding_boxes=caixa,
        min_object_covered=0.0,
        aspect_ratio_range=(0.75, 1.33),
        area_range=(0.25, 1.0),
        max_attempts=20,
        use_image_if_no_bounding_boxes=True,
    )
    x = tf.slice(x, inicio, tamanho)
    return tf.image.resize(x, (TAMANHO, TAMANHO))


def afastar(x):
    x = tf.image.resize(x, (TAMANHO, TAMANHO))
    lado = tf.random.uniform([], int(TAMANHO * 0.4), int(TAMANHO * 0.85), dtype=tf.int32)

    fundo = tf.image.resize(tf.image.resize(x, (16, 16)), (TAMANHO, TAMANHO), method="bicubic")
    fundo = tf.clip_by_value(fundo, 0.0, 255.0)

    pequeno = tf.image.resize(x, (lado, lado))
    topo = tf.random.uniform([], 0, TAMANHO - lado + 1, dtype=tf.int32)
    esquerda = tf.random.uniform([], 0, TAMANHO - lado + 1, dtype=tf.int32)
    pequeno = tf.image.pad_to_bounding_box(pequeno, topo, esquerda, TAMANHO, TAMANHO)
    dura = tf.image.pad_to_bounding_box(
        tf.ones([lado, lado, 1]), topo, esquerda, TAMANHO, TAMANHO
    )

    colado = fundo * (1.0 - dura) + pequeno * dura
    suave = tf.image.resize(tf.image.resize(dura, (56, 56)), (TAMANHO, TAMANHO))
    suave = tf.clip_by_value(suave, 0.0, 1.0)
    return fundo * (1.0 - suave) + colado * suave


def baixa_resolucao(x):
    lado = tf.random.uniform([], 64, 200, dtype=tf.int32)
    x = tf.image.resize(x, (lado, lado))
    return tf.image.resize(x, (TAMANHO, TAMANHO))


def compressao_jpeg(x):
    x = tf.cast(tf.round(tf.clip_by_value(x, 0.0, 255.0)), tf.uint8)
    x = tf.image.random_jpeg_quality(x, 30, 90)
    return tf.cast(x, tf.float32)


def ruido(x):
    sigma = tf.random.uniform([], 2.0, 12.0)
    return x + tf.random.normal(tf.shape(x), stddev=sigma)


def perturbar(x):
    x = tf.cond(
        tf.random.uniform([]) < 0.5,
        lambda: recorte_aleatorio(x),
        lambda: afastar(x),
    )
    x = tf.ensure_shape(x, [TAMANHO, TAMANHO, 3])
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_flip_up_down(x)
    x = tf.image.random_brightness(x, 40.0)
    x = tf.image.random_contrast(x, 0.75, 1.25)
    x = tf.image.random_saturation(x, 0.75, 1.25)
    x = com_probabilidade(0.5, baixa_resolucao, x)
    x = com_probabilidade(0.5, compressao_jpeg, x)
    x = com_probabilidade(0.3, ruido, x)
    return tf.clip_by_value(x, 0.0, 255.0)


def carregar(caminho):
    imagem = tf.io.read_file(caminho)
    imagem = tf.image.decode_image(imagem, channels=3, expand_animations=False)
    imagem.set_shape([None, None, 3])
    imagem = perturbar(tf.cast(imagem, tf.float32))
    imagem.set_shape([TAMANHO, TAMANHO, 3])
    return tf.keras.applications.efficientnet.preprocess_input(imagem)


def extrair(df, modelo):
    caminhos = [str(caminho_absoluto(c)) for c in df["path"]]
    dataset = (
        tf.data.Dataset.from_tensor_slices(caminhos)
        .map(carregar, num_parallel_calls=AUTOTUNE)
        .batch(LOTE)
        .prefetch(AUTOTUNE)
    )
    return modelo.predict(dataset, verbose=1)


def guardar_exemplos(treino):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    amostra = treino.drop_duplicates("path").sample(6, random_state=SEED)
    GRAFICOS.mkdir(parents=True, exist_ok=True)
    destino = GRAFICOS / "exemplos_aumento_v2.png"
    tf.keras.utils.set_random_seed(SEED)

    fig, eixos = plt.subplots(len(amostra), 4, figsize=(8, 2 * len(amostra)))
    titulos = ["Original", "Aumento 1", "Aumento 2", "Aumento 3"]
    for i, caminho in enumerate(amostra["path"]):
        c = str(caminho_absoluto(caminho))
        bruta = tf.image.decode_image(
            tf.io.read_file(c), channels=3, expand_animations=False
        )
        original = tf.image.resize(tf.cast(bruta, tf.float32), (TAMANHO, TAMANHO))
        imagens = [original] + [carregar(c) for _ in range(3)]
        for j, imagem in enumerate(imagens):
            eixos[i][j].imshow(np.clip(imagem.numpy(), 0, 255).astype("uint8"))
            eixos[i][j].axis("off")
            if i == 0:
                eixos[i][j].set_title(titulos[j], fontsize=9)
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)
    print("Exemplos guardados em:", destino)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--copias", type=int, default=2)
    parser.add_argument("--limite", type=int, default=None)
    parser.add_argument("--exemplos", action="store_true")
    args = parser.parse_args()

    treino = pd.read_csv(DIV3 / "train_balanceado.csv")
    validacao = pd.read_csv(DIV2 / "val.csv")

    if args.exemplos:
        guardar_exemplos(treino)
        return

    modelo = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(TAMANHO, TAMANHO, 3),
        pooling="avg",
    )
    modelo.trainable = False

    if args.limite:
        tf.keras.utils.set_random_seed(SEED)
        amostra = treino.sample(args.limite, random_state=SEED)
        inicio = time.time()
        extrair(amostra, modelo)
        duracao = time.time() - inicio
        taxa = args.limite / duracao
        total = args.copias * len(treino) + len(validacao)
        print(f"\n{args.limite} imagens em {duracao:.1f}s ({taxa:.1f} img/s)")
        print(f"Estimativa para {total} imagens: {total / taxa / 60:.1f} min")
        return

    SAIDA.mkdir(parents=True, exist_ok=True)
    tarefas = [("validacao_pert", validacao, 2000)]
    tarefas += [(f"treino_aug{k}", treino, 100 + k) for k in range(args.copias)]

    for nome, df, deslocamento in tarefas:
        destino = SAIDA / f"efficientnetb0_{nome}_X.npy"
        if destino.exists():
            print(f"{destino.name} ja existe; a saltar.")
            continue
        tf.keras.utils.set_random_seed(SEED + deslocamento)
        inicio = time.time()
        X = extrair(df, modelo).astype(np.float32)
        np.save(destino, X)
        print(f"{nome}: {X.shape} em {(time.time() - inicio) / 60:.1f} min")


if __name__ == "__main__":
    main()
