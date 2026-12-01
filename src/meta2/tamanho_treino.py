import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

PROJECT_DIR = Path(__file__).resolve().parents[2]
CARAC = PROJECT_DIR / "data" / "caracteristicas"
SPLITS3 = PROJECT_DIR / "data" / "splits_meta3"
RES = PROJECT_DIR / "resultados_meta3"
ARQUITETURA = "efficientnetb0"

CONFIG = {
    "unidades": 384,
    "learning_rate": 0.0008515010971986128,
    "dropout": 0.4322320163868234,
    "batch_size": 128,
}
FRACOES = [0.25, 0.5, 0.75, 1.0]
SEMENTES = [1, 2, 3]
EPOCAS_MAX = 30
PACIENCIA = 5
PEQUENAS = [
    "Grape__Healthy", "Grape__Rotten",
    "Pomegranate__Healthy", "Pomegranate__Rotten",
]


def amostrar(y, fracao, semente):
    if fracao >= 1.0:
        return np.arange(len(y))
    rng = np.random.default_rng(semente * 1000 + int(fracao * 100))
    indices = []
    for classe in np.unique(y):
        posicoes = np.flatnonzero(y == classe)
        n = max(1, int(round(len(posicoes) * fracao)))
        indices.extend(rng.choice(posicoes, size=n, replace=False))
    return np.sort(np.array(indices))


def treinar_e_avaliar(X_tr, y_tr, X_val, y_val, num_classes, semente):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(semente)

    modelo = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_tr.shape[1],)),
        tf.keras.layers.Dense(CONFIG["unidades"], activation="relu"),
        tf.keras.layers.Dropout(CONFIG["dropout"]),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(CONFIG["learning_rate"]),
        loss="sparse_categorical_crossentropy",
    )
    paragem = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PACIENCIA, restore_best_weights=True
    )

    inicio = perf_counter()
    hist = modelo.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=EPOCAS_MAX,
        batch_size=CONFIG["batch_size"],
        callbacks=[paragem],
        verbose=0,
    )
    tempo = perf_counter() - inicio

    previsao = modelo.predict(X_val, batch_size=512, verbose=0).argmax(axis=1)
    return previsao, len(hist.history["loss"]), tempo


def main():
    classes = json.loads((CARAC / "classes.json").read_text(encoding="utf-8"))
    class_to_id = {c: i for i, c in enumerate(classes)}
    num_classes = len(classes)
    ids_pequenas = [class_to_id[c] for c in PEQUENAS]

    X_tr = np.load(CARAC / f"{ARQUITETURA}_treino_X.npy")
    X_val = np.load(CARAC / f"{ARQUITETURA}_validacao_X.npy")
    y_tr = np.load(CARAC / "treino_y.npy")
    y_val = np.load(CARAC / "validacao_y.npy")

    treino_df = pd.read_csv(SPLITS3 / "train_balanceado.csv")
    if len(treino_df) != len(y_tr) or not (
        treino_df["class"].map(class_to_id).values == y_tr
    ).all():
        raise ValueError("train_balanceado.csv não está alinhado com as características.")
    copia = treino_df["copia"].values

    linhas = []
    for fracao in FRACOES:
        for semente in SEMENTES:
            idx = amostrar(y_tr, fracao, semente)
            previsao, epocas, tempo = treinar_e_avaliar(
                X_tr[idx], y_tr[idx], X_val, y_val, num_classes, semente
            )
            f1_classes = f1_score(
                y_val, previsao, labels=range(num_classes),
                average=None, zero_division=0,
            )
            linha = {
                "fracao": fracao,
                "semente": semente,
                "imagens_treino": int(len(idx)),
                "imagens_originais": int((copia[idx] == 0).sum()),
                "f1_macro_val": float(f1_classes.mean()),
                "accuracy_val": float(accuracy_score(y_val, previsao)),
                "f1_classes_pequenas": float(f1_classes[ids_pequenas].mean()),
                "epocas": epocas,
                "tempo_s": tempo,
            }
            linhas.append(linha)
            print(linha, flush=True)

    todos = pd.DataFrame(linhas)
    resumo = (
        todos.groupby("fracao")[
            ["imagens_treino", "imagens_originais", "f1_macro_val",
             "accuracy_val", "f1_classes_pequenas", "tempo_s"]
        ]
        .agg(["mean", "std"])
    )
    resumo.columns = ["_".join(c) for c in resumo.columns]
    resumo = resumo.reset_index()

    RES.mkdir(exist_ok=True)
    todos.to_csv(RES / "tamanho_treino.csv", index=False)

    plt.figure(figsize=(7, 5))
    x = resumo["fracao"] * 100
    plt.errorbar(x, resumo["f1_macro_val_mean"], yerr=resumo["f1_macro_val_std"],
                 marker="o", capsize=4, label="F1-macro (24 classes)")
    plt.errorbar(x, resumo["f1_classes_pequenas_mean"],
                 yerr=resumo["f1_classes_pequenas_std"],
                 marker="s", capsize=4, label="F1 médio (uva e romã)")
    plt.xlabel("Percentagem do treino balanceado utilizada")
    plt.ylabel("F1 de validação")
    plt.title("Impacto do tamanho do conjunto de treino")
    plt.xticks(x)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    (RES / "graficos").mkdir(exist_ok=True)
    plt.savefig(RES / "graficos" / "tamanho_treino.png", dpi=150)
    plt.close()

    try:
        with pd.ExcelWriter(
            RES / "resultados_meta3.xlsx",
            mode="a", engine="openpyxl", if_sheet_exists="replace",
        ) as escritor:
            todos.to_excel(escritor, sheet_name="Tamanho_treino", index=False)
            resumo.to_excel(escritor, sheet_name="Tamanho_treino_resumo", index=False)
        print("Folhas adicionadas ao Excel.")
    except (PermissionError, FileNotFoundError) as erro:
        print("Não foi possível escrever no Excel (está aberto?):", erro)

    print("\n", resumo.round(4).to_string(index=False))


if __name__ == "__main__":
    main()