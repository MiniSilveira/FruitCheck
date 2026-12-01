
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

PROJECT_DIR = Path(__file__).resolve().parents[2]
CARAC = PROJECT_DIR / "data" / "caracteristicas"
AUG = PROJECT_DIR / "data" / "caracteristicas_aumentadas"
DIV2 = PROJECT_DIR / "data" / "splits_meta2"
SAIDA = PROJECT_DIR / "modelo_aumentado"

TAMANHO = 224
LOTE = 64
SEED = 42
ARQ = "efficientnetb0"
COPIAS = 2
EPOCAS_MAX = 30
PACIENCIA = 5
CONFIG = {
    "unidades": 384,
    "learning_rate": 0.0008515010971986128,
    "dropout": 0.4322320163868234,
    "batch_size": 128,
}


def caminho_absoluto(caminho):
    return PROJECT_DIR / Path(str(caminho).replace("\\", "/"))


def dataset_imagens(df):
    caminhos = [str(caminho_absoluto(c)) for c in df["path"]]

    def carregar(caminho):
        imagem = tf.io.read_file(caminho)
        imagem = tf.image.decode_image(imagem, channels=3, expand_animations=False)
        imagem.set_shape([None, None, 3])
        return tf.image.resize(tf.cast(imagem, tf.float32), (TAMANHO, TAMANHO))

    return (
        tf.data.Dataset.from_tensor_slices(caminhos)
        .map(carregar, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(LOTE)
        .prefetch(tf.data.AUTOTUNE)
    )


def avaliar(topo, X, y):
    prob = topo.predict(X, batch_size=512, verbose=0)
    previsao = prob.argmax(axis=1)
    return (
        float(f1_score(y, previsao, average="macro")),
        float(accuracy_score(y, previsao)),
        prob,
    )


def tabela_limiares(prob, y):
    confianca = prob.max(axis=1)
    certo = prob.argmax(axis=1) == y
    linhas = []
    for limiar in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
        aceites = confianca >= limiar
        linhas.append({
            "limiar": limiar,
            "imagens_aceites_%": aceites.mean() * 100,
            "accuracy_nas_aceites_%": certo[aceites].mean() * 100 if aceites.any() else float("nan"),
            "corretas_rejeitadas_%": (certo & ~aceites).sum() / certo.sum() * 100,
            "erros_rejeitados_%": (~certo & ~aceites).sum() / max((~certo).sum(), 1) * 100,
        })
    return pd.DataFrame(linhas).round(2)


def main():
    if (SAIDA / "metadados.json").exists():
        raise FileExistsError("O modelo aumentado ja foi guardado. Apaga a pasta modelo_aumentado so se for necessario.")

    amostra = np.random.default_rng(0).uniform(0, 255, (2, TAMANHO, TAMANHO, 3)).astype("float32")
    if not np.allclose(tf.keras.applications.efficientnet.preprocess_input(amostra.copy()), amostra):
        raise RuntimeError("O pre-processamento do EfficientNet ja nao e a identidade.")

    classes = json.loads((CARAC / "classes.json").read_text(encoding="utf-8"))
    num_classes = len(classes)

    X_tr = np.load(CARAC / f"{ARQ}_treino_X.npy")
    y_tr = np.load(CARAC / "treino_y.npy")
    X_val = np.load(CARAC / f"{ARQ}_validacao_X.npy")
    y_val = np.load(CARAC / "validacao_y.npy")
    X_pert = np.load(AUG / f"{ARQ}_validacao_pert_X.npy")
    X_aug = [np.load(AUG / f"{ARQ}_treino_aug{k}_X.npy") for k in range(COPIAS)]

    X = np.concatenate([X_tr] + X_aug)
    y = np.tile(y_tr, 1 + COPIAS)
    print("Amostras de treino:", len(X))
    print("O conjunto de teste nao e usado neste script.")

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    topo = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X.shape[1],)),
        tf.keras.layers.Dense(CONFIG["unidades"], activation="relu"),
        tf.keras.layers.Dropout(CONFIG["dropout"]),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ], name="topo")
    topo.compile(
        optimizer=tf.keras.optimizers.Adam(CONFIG["learning_rate"]),
        loss="sparse_categorical_crossentropy",
    )
    paragem = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PACIENCIA, restore_best_weights=True
    )
    hist = topo.fit(
        X, y,
        validation_data=(X_val, y_val),
        epochs=EPOCAS_MAX,
        batch_size=CONFIG["batch_size"],
        callbacks=[paragem],
        verbose=2,
    )
    val_loss = hist.history["val_loss"]

    f1_limpa, acc_limpa, prob_limpa = avaliar(topo, X_val, y_val)
    f1_pert, acc_pert, prob_pert = avaliar(topo, X_pert, y_val)
    print(f"\nValidacao limpa: F1-macro {f1_limpa:.4f} | accuracy {acc_limpa:.4f}")
    print(f"Validacao perturbada: F1-macro {f1_pert:.4f} | accuracy {acc_pert:.4f}")
    print("\nLimiares na validacao limpa:")
    print(tabela_limiares(prob_limpa, y_val).to_string(index=False))
    print("\nLimiares na validacao perturbada:")
    print(tabela_limiares(prob_pert, y_val).to_string(index=False))

    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet",
        input_shape=(TAMANHO, TAMANHO, 3), pooling="avg",
    )
    base.trainable = False
    entrada = tf.keras.Input(shape=(TAMANHO, TAMANHO, 3), name="imagem")
    modelo = tf.keras.Model(entrada, topo(base(entrada, training=False)), name="fruitcheck_aumentado")

    validacao_df = pd.read_csv(DIV2 / "val.csv")
    imagens = np.concatenate([lote.numpy() for lote in dataset_imagens(validacao_df.head(64))])
    dif = np.abs(modelo.predict(imagens, verbose=0) - topo.predict(X_val[:64], verbose=0)).max()
    print(f"\nDiferenca maxima entre modelo completo e caracteristicas guardadas: {dif:.6f}")
    if dif > 1e-2:
        raise RuntimeError("O modelo completo nao reproduz as caracteristicas guardadas.")

    SAIDA.mkdir(exist_ok=True)
    ficheiro = SAIDA / "fruitcheck_efficientnetb0_aumentado.keras"
    modelo.save(ficheiro)
    (SAIDA / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    metadados = {
        "data": datetime.now().isoformat(),
        "arquitetura_base": ARQ,
        "tamanho_imagem": TAMANHO,
        "pre_processamento": "identidade (EfficientNet inclui a normalizacao no modelo; entrada 0-255)",
        "hiperparametros": CONFIG,
        "copias_aumentadas": COPIAS,
        "amostras_treino": int(len(X)),
        "seed": SEED,
        "epocas_treinadas": len(val_loss),
        "melhor_epoca": int(np.argmin(val_loss)) + 1,
        "validacao_limpa": {"f1_macro": f1_limpa, "accuracy": acc_limpa},
        "validacao_perturbada": {"f1_macro": f1_pert, "accuracy": acc_pert},
        "teste": "nao avaliado",
        "tensorflow": tf.__version__,
    }
    (SAIDA / "metadados.json").write_text(json.dumps(metadados, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Modelo guardado em:", ficheiro)


if __name__ == "__main__":
    main()
