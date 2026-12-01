import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)

PROJECT_DIR = Path(__file__).resolve().parents[2]
CARAC = PROJECT_DIR / "data" / "caracteristicas"
DIV2 = PROJECT_DIR / "data" / "splits_meta2"
RES = PROJECT_DIR / "resultados_meta3"
MODELO_DIR = PROJECT_DIR / "modelo"

TAMANHO = 224
LOTE = 64
SEED = 42
EPOCAS_MAX = 30
PACIENCIA = 5
ARQUITETURA = "efficientnetb0"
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


def main():
    marcador = RES / "avaliacao_teste.json"
    if marcador.exists():
        raise FileExistsError(
            "O teste já foi avaliado. Apaga avaliacao_teste.json só se for mesmo necessário."
        )

    amostra = np.random.default_rng(0).uniform(0, 255, (2, TAMANHO, TAMANHO, 3)).astype("float32")
    if not np.allclose(
        tf.keras.applications.efficientnet.preprocess_input(amostra.copy()), amostra
    ):
        raise RuntimeError("O pré-processamento do EfficientNet já não é a identidade.")

    classes = json.loads((CARAC / "classes.json").read_text(encoding="utf-8"))
    num_classes = len(classes)
    class_to_id = {c: i for i, c in enumerate(classes)}

    X_tr = np.load(CARAC / f"{ARQUITETURA}_treino_X.npy")
    X_val = np.load(CARAC / f"{ARQUITETURA}_validacao_X.npy")
    y_tr = np.load(CARAC / "treino_y.npy")
    y_val = np.load(CARAC / "validacao_y.npy")

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)

    topo = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_tr.shape[1],)),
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
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=EPOCAS_MAX,
        batch_size=CONFIG["batch_size"],
        callbacks=[paragem],
        verbose=2,
    )
    val_loss = hist.history["val_loss"]
    prev_val = topo.predict(X_val, batch_size=512, verbose=0).argmax(axis=1)
    f1_val = float(f1_score(y_val, prev_val, average="macro"))
    print(f"\nF1-macro de validação: {f1_val:.4f}")

    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet",
        input_shape=(TAMANHO, TAMANHO, 3), pooling="avg",
    )
    base.trainable = False

    entrada = tf.keras.Input(shape=(TAMANHO, TAMANHO, 3), name="imagem")
    modelo = tf.keras.Model(entrada, topo(base(entrada, training=False)), name="fruitcheck")

    validacao_df = pd.read_csv(DIV2 / "val.csv")
    amostra_val = validacao_df.head(64)
    imagens = np.concatenate([lote.numpy() for lote in dataset_imagens(amostra_val)])
    dif = np.abs(modelo.predict(imagens, verbose=0) - topo.predict(X_val[:64], verbose=0)).max()
    print(f"Diferença máxima entre modelo completo e características guardadas: {dif:.6f}")
    if dif > 1e-2:
        raise RuntimeError("O modelo completo não reproduz as características guardadas.")

    MODELO_DIR.mkdir(exist_ok=True)
    ficheiro_modelo = MODELO_DIR / "fruitcheck_efficientnetb0.keras"
    modelo.save(ficheiro_modelo)
    (MODELO_DIR / "classes.json").write_text(
        json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Modelo guardado:", ficheiro_modelo)

    carregado = tf.keras.models.load_model(ficheiro_modelo)

    teste_df = pd.read_csv(DIV2 / "test.csv")
    y_true = teste_df["class"].map(class_to_id).values
    if np.isnan(y_true.astype(float)).any():
        raise ValueError("O teste tem classes desconhecidas.")

    probabilidades = carregado.predict(dataset_imagens(teste_df), verbose=1)
    y_pred = probabilidades.argmax(axis=1)

    metricas = {
        "imagens_teste": int(len(teste_df)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_ponderado": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    print("\nMétricas no teste:")
    for nome, valor in metricas.items():
        print(f"  {nome}: {valor:.4f}" if isinstance(valor, float) else f"  {nome}: {valor}")

    relatorio = pd.DataFrame(classification_report(
        y_true, y_pred, labels=range(num_classes), target_names=classes,
        output_dict=True, zero_division=0,
    )).T
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))

    confusoes = [
        {"classe_real": classes[i], "classe_prevista": classes[j], "imagens": int(cm[i, j])}
        for i in range(num_classes) for j in range(num_classes)
        if i != j and cm[i, j] > 0
    ]
    confusoes = pd.DataFrame(confusoes).sort_values("imagens", ascending=False).head(15)
    print("\nConfusões mais frequentes:\n", confusoes.to_string(index=False))

    RES.mkdir(exist_ok=True)
    (RES / "graficos").mkdir(exist_ok=True)

    previsoes = teste_df[["path", "class"]].copy()
    previsoes["prevista"] = [classes[i] for i in y_pred]
    previsoes["confianca"] = probabilidades.max(axis=1)
    previsoes.to_csv(RES / "previsoes_teste.csv", index=False)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(RES / "matriz_confusao_teste.csv")
    relatorio.to_csv(RES / "metricas_por_classe_teste.csv")

    normalizada = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(13, 11))
    imagem = ax.imshow(normalizada, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(classes, rotation=90, fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")
    ax.set_title("Matriz de confusão no teste (normalizada por linha)")
    fig.colorbar(imagem, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RES / "graficos" / "matriz_confusao_teste.png", dpi=150)
    plt.close(fig)

    metadados = {
        "data": datetime.now().isoformat(),
        "arquitetura_base": ARQUITETURA,
        "tamanho_imagem": TAMANHO,
        "pre_processamento": "identidade (EfficientNet inclui a normalização no modelo; entrada 0-255)",
        "hiperparametros": CONFIG,
        "seed": SEED,
        "epocas_treinadas": len(val_loss),
        "melhor_epoca": int(np.argmin(val_loss)) + 1,
        "f1_macro_validacao": f1_val,
        "metricas_teste": metricas,
        "tensorflow": tf.__version__,
    }
    (MODELO_DIR / "metadados.json").write_text(
        json.dumps(metadados, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    marcador.write_text(json.dumps(metadados, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        with pd.ExcelWriter(
            RES / "resultados_meta3.xlsx",
            mode="a", engine="openpyxl", if_sheet_exists="replace",
        ) as escritor:
            pd.DataFrame([metricas]).to_excel(escritor, sheet_name="Teste_final", index=False)
            relatorio.reset_index().rename(columns={"index": "classe"}).to_excel(
                escritor, sheet_name="Teste_por_classe", index=False
            )
            confusoes.to_excel(escritor, sheet_name="Teste_confusoes", index=False)
        print("Folhas adicionadas ao Excel.")
    except (PermissionError, FileNotFoundError) as erro:
        print("Não foi possível escrever no Excel (está aberto?):", erro)


if __name__ == "__main__":
    main()