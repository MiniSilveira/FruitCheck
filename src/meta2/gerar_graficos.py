# -*- coding: utf-8 -*-
"""
Created on Sun Nov  1 03:04:58 2026

@author: minis
"""

# -*- coding: utf-8 -*-

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTADOS = PROJECT_DIR / "resultados_meta2"
DESTINO = RESULTADOS / "graficos_relatorio"

CORES = {
    "referencia": "#555555",
    "PSO": "#0072B2",
    "FA": "#D55E00",
}

NOMES = {
    "referencia": "Referência",
    "PSO": "PSO",
    "FA": "Firefly",
}

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
})


def ler_json(caminho):
    with caminho.open(encoding="utf-8") as ficheiro:
        return json.load(ficheiro)


def unico(candidatos, descricao):
    candidatos = list(candidatos)
    if len(candidatos) != 1:
        raise RuntimeError(
            f"{descricao}: encontrados {len(candidatos)} "
            "registos válidos. É necessário escolher uma execução."
        )
    return candidatos[0]


def guardar(fig, nome):
    fig.tight_layout()
    fig.savefig(DESTINO / f"{nome}.png", dpi=220)
    fig.savefig(DESTINO / f"{nome}.pdf")
    plt.close(fig)


def main():
    pesquisas = {}
    treinos = {}

    for nome in ("PSO", "FA"):
        candidatos = []
        for caminho in RESULTADOS.glob(
            f"pesquisa_{nome.lower()}_*/pesquisa.json"
        ):
            dados = ler_json(caminho)
            if (
                dados.get("algoritmo") == nome
                and dados.get("estado") == "concluida_por_orcamento"
            ):
                candidatos.append((caminho, dados))

        pesquisas[nome] = unico(
            candidatos, f"Pesquisa {nome}"
        )

    for nome in ("referencia", "PSO", "FA"):
        candidatos = []
        for caminho in RESULTADOS.glob(
            f"treino_final_{nome.lower()}_*/registo.json"
        ):
            dados = ler_json(caminho)
            historico = caminho.parent / "historico.json"
            if (
                dados.get("configuracao") == nome
                and dados.get("estado") == "concluido"
                and historico.is_file()
            ):
                candidatos.append(
                    (caminho, dados, ler_json(historico))
                )

        treinos[nome] = unico(
            candidatos, f"Treino {nome}"
        )

    avaliacao = unico(
        RESULTADOS.glob("avaliacao_final_*/comparacao_final.json"),
        "Avaliação final",
    )
    comparacao = pd.DataFrame(ler_json(avaliacao))
    comparacao = comparacao.set_index("configuracao").loc[
        ["referencia", "PSO", "FA"]
    ]

    DESTINO.mkdir(parents=True, exist_ok=True)

    fontes = {
        "pesquisas": {
            nome: str(item[0])
            for nome, item in pesquisas.items()
        },
        "treinos": {
            nome: str(item[0])
            for nome, item in treinos.items()
        },
        "avaliacao": str(avaliacao),
    }
    with (DESTINO / "fontes.json").open(
        "w", encoding="utf-8"
    ) as ficheiro:
        json.dump(fontes, ficheiro, ensure_ascii=False, indent=4)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    linhas_pesquisa = []

    for nome, (_, dados) in pesquisas.items():
        avaliacoes = sorted(
            dados["avaliacoes"], key=lambda item: item["avaliacao"]
        )
        x = [item["avaliacao"] for item in avaliacoes]
        f1 = np.array([
            item["f1_macro_validacao"] for item in avaliacoes
        ])
        melhor = np.maximum.accumulate(f1)

        ax.step(
            x, melhor * 100,
            where="post",
            color=CORES[nome],
            label=NOMES[nome],
            linewidth=2,
        )

        for numero, valor, acumulado in zip(x, f1, melhor):
            linhas_pesquisa.append({
                "algoritmo": nome,
                "avaliacao_nova": numero,
                "f1_macro_validacao": valor,
                "melhor_f1_acumulado": acumulado,
            })

    ax.set(
        xlabel="Número de avaliações novas",
        ylabel="Melhor F1-macro de validação (%)",
        title="Evolução das pesquisas — cinco épocas por configuração",
    )
    ax.legend()
    guardar(fig, "01_evolucao_pesquisas")
    pd.DataFrame(linhas_pesquisa).to_csv(
        DESTINO / "evolucao_pesquisas.csv",
        index=False, encoding="utf-8-sig",
    )

    fig, eixos = plt.subplots(
        2, 3, figsize=(14, 7), sharex="col"
    )

    for coluna, (nome, (_, registo, hist)) in enumerate(
        treinos.items()
    ):
        epocas = np.arange(1, len(hist["loss"]) + 1)
        selecionada = registo["melhor_epoca_val_loss"]

        for linha, treino, validacao, titulo in (
            (0, "accuracy", "val_accuracy", "Accuracy (%)"),
            (1, "loss", "val_loss", "Loss"),
        ):
            ax = eixos[linha, coluna]
            fator = 100 if linha == 0 else 1

            ax.plot(
                epocas, np.array(hist[treino]) * fator,
                label="Treino", color="#0072B2",
            )
            ax.plot(
                epocas, np.array(hist[validacao]) * fator,
                label="Validação", color="#D55E00",
            )
            ax.axvline(
                selecionada, color="gray",
                linestyle=":", label="Época selecionada",
            )
            ax.set_ylabel(titulo)
            ax.legend(fontsize=8)

            if linha == 0:
                ax.set_title(NOMES[nome])
            else:
                ax.set_xlabel("Época")

    guardar(fig, "02_curvas_treino")

    fig, ax = plt.subplots(figsize=(9, 5))
    metricas = [
        "accuracy", "precision_macro", "recall_macro", "f1_macro"
    ]
    etiquetas = [
        "Accuracy", "Precision-macro", "Recall-macro", "F1-macro"
    ]
    x = np.arange(len(metricas))
    largura = 0.24

    for indice, nome in enumerate(comparacao.index):
        valores = comparacao.loc[nome, metricas].to_numpy(
            dtype=float
        ) * 100
        barras = ax.bar(
            x + (indice - 1) * largura,
            valores, largura,
            label=NOMES[nome], color=CORES[nome],
        )
        ax.bar_label(
            barras, labels=[f"{v:.2f}" for v in valores],
            padding=3, fontsize=8,
        )

    ax.set_xticks(x, etiquetas)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Resultado no teste (%)")
    ax.set_title("Comparação final no mesmo conjunto de teste")
    ax.legend(loc="lower left")
    guardar(fig, "03_metricas_teste")

    linhas_custo = []
    for nome, (_, registo, _) in treinos.items():
        pesquisa_horas = (
            pesquisas[nome][1]["tempo_pesquisa_segundos"] / 3600
            if nome in pesquisas else 0.0
        )
        treino_horas = registo["tempo_treino_segundos"] / 3600
        linhas_custo.append({
            "configuracao": nome,
            "pesquisa_horas": pesquisa_horas,
            "treino_final_horas": treino_horas,
            "total_horas": pesquisa_horas + treino_horas,
        })

    custos = pd.DataFrame(linhas_custo).set_index("configuracao")

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(custos))
    pesquisa = custos["pesquisa_horas"].to_numpy()
    treino = custos["treino_final_horas"].to_numpy()

    ax.bar(x, pesquisa, label="Pesquisa", color="#56B4E9")
    ax.bar(
        x, treino, bottom=pesquisa,
        label="Treino final", color="#E69F00",
    )

    for i, total in enumerate(custos["total_horas"]):
        ax.text(i, total + 0.1, f"{total:.2f} h", ha="center")

    ax.set_xticks(x, [NOMES[n] for n in custos.index])
    ax.set_ylabel("Tempo de execução (horas)")
    ax.set_title("Esforço computacional: pesquisa e treino final")
    ax.set_ylim(0, custos["total_horas"].max() * 1.18)
    ax.legend()
    guardar(fig, "04_esforco_computacional")

    custos.to_csv(
        DESTINO / "tempos_comparacao.csv",
        encoding="utf-8-sig",
    )
    comparacao.to_csv(
        DESTINO / "metricas_comparacao.csv",
        encoding="utf-8-sig",
    )

    print("\nGráficos concluídos.")
    print("Pasta:", DESTINO)
    print("Foram criados quatro gráficos, em PNG e PDF.")


if __name__ == "__main__":
    main()