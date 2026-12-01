import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
RES = PROJECT_DIR / "resultados_meta3"
GRAF = RES / "graficos"
ALGS = ["RANDOM", "GRID", "PSO", "FA"]
HIPER = ["unidades", "learning_rate", "dropout", "batch_size"]
CORES = {"RANDOM": "tab:blue", "GRID": "tab:green", "PSO": "tab:orange", "FA": "tab:red"}


def ultima_concluida(alg):
    candidatas = []
    for pasta in sorted(RES.glob(f"pesquisa_{alg.lower()}_*")):
        ficheiro = pasta / "pesquisa.json"
        if not ficheiro.exists():
            continue
        reg = json.loads(ficheiro.read_text(encoding="utf-8"))
        if reg.get("estado") == "concluida_por_orcamento":
            candidatas.append((pasta, reg))
    if not candidatas:
        raise FileNotFoundError(f"Sem pesquisa concluída para {alg}")
    return candidatas[-1]


def nos_limites(posicao):
    if not isinstance(posicao, list):
        return np.nan
    return any(c <= 0.0 or c >= 1.0 for c in posicao)


def main():
    GRAF.mkdir(parents=True, exist_ok=True)
    pesquisas, dfs = {}, {}

    for alg in ALGS:
        pasta, reg = ultima_concluida(alg)
        pesquisas[alg] = reg
        d = pd.DataFrame(reg["avaliacoes"])
        d["algoritmo"] = alg
        d["melhor_ate_agora"] = d["f1_macro_validacao"].cummax()
        d["nos_limites"] = d["posicao_proposta"].apply(nos_limites)
        dfs[alg] = d
        print(alg, "->", pasta.name)

    todos = pd.concat(dfs.values(), ignore_index=True)

    linhas = []
    for alg, d in dfs.items():
        reg = pesquisas[alg]
        melhor = d.loc[d["f1_macro_validacao"].idxmax()]
        linhas.append({
            "algoritmo": alg,
            "avaliacoes_novas": reg["avaliacoes_novas"],
            "chamadas_tentadas": reg["chamadas_tentadas"],
            "resultados_reutilizados": reg["resultados_reutilizados"],
            "melhor_f1": d["f1_macro_validacao"].max(),
            "f1_medio": d["f1_macro_validacao"].mean(),
            "f1_mediano": d["f1_macro_validacao"].median(),
            "f1_desvio": d["f1_macro_validacao"].std(),
            "pior_f1": d["f1_macro_validacao"].min(),
            "avaliacao_do_melhor": int(melhor["avaliacao"]),
            "epocas_medias": d["epocas_treinadas"].mean(),
            "tempo_pesquisa_min": reg["tempo_pesquisa_segundos"] / 60,
            "posicoes_nos_limites": d["nos_limites"].sum() if alg in ("PSO", "FA") else np.nan,
            **{f"melhor_{h}": melhor[h] for h in HIPER},
        })
    resumo = pd.DataFrame(linhas)

    base = todos[["f1_macro_validacao", *HIPER]].copy()
    base["learning_rate"] = np.log10(base["learning_rate"])
    sensib = (
        base.corr(method="spearman")["f1_macro_validacao"]
        .drop("f1_macro_validacao")
        .rename("correlacao_spearman_com_f1")
        .reset_index()
        .rename(columns={"index": "hiperparametro"})
    )

    top10 = todos.sort_values("f1_macro_validacao", ascending=False).head(10)
    colunas = ["algoritmo", "avaliacao", *HIPER, "f1_macro_validacao",
               "accuracy_validacao", "epocas_treinadas", "tempo_avaliacao_segundos"]

    with pd.ExcelWriter(RES / "resultados_meta3.xlsx") as escritor:
        resumo.to_excel(escritor, sheet_name="Resumo", index=False)
        todos[colunas].to_excel(escritor, sheet_name="Todas_avaliacoes", index=False)
        top10[colunas].to_excel(escritor, sheet_name="Top10", index=False)
        sensib.to_excel(escritor, sheet_name="Sensibilidade", index=False)
        for alg, d in dfs.items():
            d[colunas + ["melhor_ate_agora"]].to_excel(
                escritor, sheet_name=alg, index=False
            )

    plt.figure(figsize=(8, 5))
    for alg, d in dfs.items():
        plt.step(d["avaliacao"], d["melhor_ate_agora"], where="post",
                 label=alg, color=CORES[alg])
    plt.xlabel("Avaliação")
    plt.ylabel("Melhor F1-macro de validação até ao momento")
    plt.title("Convergência dos métodos de otimização")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(GRAF / "convergencia.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.boxplot([dfs[a]["f1_macro_validacao"] for a in ALGS])
    plt.xticks(range(1, len(ALGS) + 1), ALGS)
    plt.ylabel("F1-macro de validação")
    plt.title("Distribuição do F1-macro por método")
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(GRAF / "distribuicao_f1.png", dpi=150)
    plt.close()

    fig, eixos = plt.subplots(2, 2, figsize=(11, 8))
    for ax, h, escala in [
        (eixos[0, 0], "learning_rate", "log"),
        (eixos[0, 1], "dropout", "linear"),
        (eixos[1, 0], "unidades", "linear"),
    ]:
        for alg, d in dfs.items():
            ax.scatter(d[h], d["f1_macro_validacao"], s=18, alpha=0.7,
                       label=alg, color=CORES[alg])
        ax.set_xscale(escala)
        ax.set_xlabel(h)
        ax.set_ylabel("F1-macro de validação")
        ax.grid(alpha=0.3)
    eixos[0, 0].legend()

    batches = sorted(todos["batch_size"].unique())
    eixos[1, 1].boxplot(
     [todos.loc[todos["batch_size"] == b, "f1_macro_validacao"] for b in batches]
     )
    eixos[1, 1].set_xticks(range(1, len(batches) + 1))
    eixos[1, 1].set_xticklabels([str(b) for b in batches])
    eixos[1, 1].set_xlabel("batch_size")
    eixos[1, 1].set_ylabel("F1-macro de validação")
    eixos[1, 1].grid(alpha=0.3, axis="y")

    fig.suptitle("Sensibilidade aos hiperparâmetros (todas as avaliações)")
    fig.tight_layout()
    fig.savefig(GRAF / "sensibilidade.png", dpi=150)
    plt.close(fig)

    print("\n", resumo.round(4).to_string(index=False))
    print("\n", sensib.round(3).to_string(index=False))
    print("\nFicheiros em:", RES)


if __name__ == "__main__":
    main()