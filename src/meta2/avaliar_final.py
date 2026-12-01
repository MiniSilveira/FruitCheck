# -*- coding: utf-8 -*-


import hashlib
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    log_loss,
    precision_recall_fscore_support,
)

from dados import (
    PROJECT_DIR,
    DIVISOES,
    carregar_treino_validacao,
    criar_dataset,
)


RESULTADOS = PROJECT_DIR / "resultados_meta2"


def guardar_json(destino, dados):
    with destino.open("w", encoding="utf-8") as ficheiro:
        json.dump(
            dados, ficheiro,
            ensure_ascii=False, indent=4, allow_nan=False
        )


def localizar_modelos():
    encontrados = {}

    for configuracao in ("referencia", "PSO", "FA"):
        candidatos = []

        for pasta in RESULTADOS.glob(
            f"treino_final_{configuracao.lower()}_*"
        ):
            ficheiro = pasta / "registo.json"
            if not ficheiro.is_file():
                continue

            with ficheiro.open(encoding="utf-8") as entrada:
                registo = json.load(entrada)

            modelo = pasta / registo.get(
                "modelo_selecionado", "melhor_modelo.keras"
            )

            if (
                registo.get("configuracao") == configuracao
                and registo.get("estado") == "concluido"
                and modelo.is_file()
            ):
                candidatos.append((modelo, registo))

        if len(candidatos) != 1:
            raise RuntimeError(
                f"{configuracao}: encontrados "
                f"{len(candidatos)} treinos completos. "
                "É necessário identificar uma única execução."
            )

        encontrados[configuracao] = candidatos[0]

    return encontrados


def executar():
    treino_df, validacao_df, classes = (
        carregar_treino_validacao()
    )
    caminho_teste = DIVISOES / "test.csv"
    teste_df = pd.read_csv(caminho_teste)

    if not {"path", "class"}.issubset(teste_df.columns):
        raise ValueError("Faltam as colunas path e class.")

    if teste_df.empty or teste_df[["path", "class"]].isna().any().any():
        raise ValueError("Teste vazio ou com valores em falta.")

    if set(teste_df["class"]) != set(classes):
        raise ValueError("As classes do teste não coincidem.")

    def caminhos(df):
        return [
            str(
                (
                    PROJECT_DIR
                    / Path(str(p).replace("\\", "/"))
                ).resolve()
            ).casefold()
            for p in df["path"]
        ]

    caminhos_teste = caminhos(teste_df)

    if len(set(caminhos_teste)) != len(caminhos_teste):
        raise ValueError("Existem caminhos duplicados no teste.")

    if set(caminhos_teste) & (
        set(caminhos(treino_df)) | set(caminhos(validacao_df))
    ):
        raise ValueError("Há caminhos partilhados com treino/validação.")

    modelos = localizar_modelos()

    hashes = {
        nome: hashlib.sha256(
            (DIVISOES / nome).read_bytes()
        ).hexdigest()
        for nome in ("train.csv", "val.csv")
    }

    for nome, (_, registo) in modelos.items():
        if registo["class_names"] != classes:
            raise ValueError(f"Ordem das classes diferente: {nome}")
        if registo["sha256_divisoes"] != hashes:
            raise ValueError(f"Divisões alteradas desde o treino: {nome}")

    teste_ds = criar_dataset(
        teste_df, classes, baralhar=False
    )
    class_to_id = {
        classe: indice for indice, classe in enumerate(classes)
    }
    y_true = teste_df["class"].map(class_to_id).to_numpy()
    labels = np.arange(len(classes))

    identificador = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    pasta = RESULTADOS / f"avaliacao_final_{identificador}"
    pasta.mkdir(parents=True, exist_ok=False)

    guardar_json(
        pasta / "metodologia.json",
        {
            "imagens_teste": len(teste_df),
            "class_names": classes,
            "sha256_teste": hashlib.sha256(
                caminho_teste.read_bytes()
            ).hexdigest(),
            "modelos": {
                nome: str(caminho)
                for nome, (caminho, _) in modelos.items()
            },
            "treino_realizado": False,
        },
    )

    resumo = []

    for nome, (caminho_modelo, registo) in modelos.items():
        print(f"\nA avaliar: {nome}", flush=True)
        tf.keras.backend.clear_session()

        modelo = tf.keras.models.load_model(
            caminho_modelo, compile=False
        )

        inicio = perf_counter()
        probabilidades = modelo.predict(teste_ds, verbose=1)
        tempo = perf_counter() - inicio

        if probabilidades.shape != (len(teste_df), len(classes)):
            raise ValueError("Dimensão inesperada das previsões.")

        if not np.isfinite(probabilidades).all():
            raise ValueError("Previsões não finitas.")

        y_pred = probabilidades.argmax(axis=1)

        precision, recall, f1, _ = (
            precision_recall_fscore_support(
                y_true, y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        )

        metricas = {
            "configuracao": nome,
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision),
            "recall_macro": float(recall),
            "f1_macro": float(f1),
            "test_loss": float(
                log_loss(y_true, probabilidades, labels=labels)
            ),
            "tempo_previsao_segundos": tempo,
            "tempo_treino_segundos": registo["tempo_treino_segundos"],
            "numero_parametros": modelo.count_params(),
            "epoca_selecionada": registo["melhor_epoca_val_loss"],
        }
        resumo.append(metricas)
        guardar_json(pasta / f"metricas_{nome}.json", metricas)

        relatorio = classification_report(
            y_true, y_pred,
            labels=labels,
            target_names=classes,
            output_dict=True,
            zero_division=0,
        )
        pd.DataFrame(relatorio).transpose().to_csv(
            pasta / f"classificacao_{nome}.csv",
            encoding="utf-8-sig",
        )

        matriz = confusion_matrix(
            y_true, y_pred, labels=labels
        )
        pd.DataFrame(
            matriz, index=classes, columns=classes
        ).to_csv(
            pasta / f"matriz_confusao_{nome}.csv",
            encoding="utf-8-sig",
        )

        fig, ax = plt.subplots(figsize=(17, 15))
        ConfusionMatrixDisplay(
            matriz, display_labels=classes
        ).plot(
            ax=ax,
            cmap="Blues",
            xticks_rotation=90,
            values_format="d",
            colorbar=False,
        )
        ax.set_title(f"Matriz de confusão — {nome}")
        fig.tight_layout()
        fig.savefig(
            pasta / f"matriz_confusao_{nome}.png",
            dpi=160,
        )
        plt.close(fig)

        previsoes = teste_df.copy()
        previsoes["classe_prevista"] = [
            classes[i] for i in y_pred
        ]
        previsoes["confianca"] = probabilidades.max(axis=1)
        previsoes.to_csv(
            pasta / f"previsoes_{nome}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        np.save(
            pasta / f"probabilidades_{nome}.npy",
            probabilidades,
        )

        pd.DataFrame(resumo).to_csv(
            pasta / "comparacao_final.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print(
            f"{nome}: accuracy={metricas['accuracy']:.4f} | "
            f"F1 macro={metricas['f1_macro']:.4f}",
            flush=True,
        )
        del modelo

    guardar_json(pasta / "comparacao_final.json", resumo)
    print("\nAvaliação concluída.")
    print("Resultados:", pasta)
    print(pd.DataFrame(resumo).to_string(index=False))


if __name__ == "__main__":
    executar()