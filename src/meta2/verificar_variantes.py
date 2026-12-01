# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 19:11:32 2026

@author: minis
"""

import re
from pathlib import Path
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]
DIVISOES = PROJECT_DIR / "data" / "splits"
RESULTADOS = PROJECT_DIR / "resultados_meta2"


def obter_nome_base(caminho):
    nome = Path(
        str(caminho).replace("\\", "/")
    ).name.casefold()

    while True:
        novo_nome = re.sub(
            r"^rotated_by_-?\d+(?:\.\d+)?_",
            "",
            nome
        )

        if novo_nome == nome:
            return nome

        nome = novo_nome


def preparar_dados(nome_csv, conjunto):
    df = pd.read_csv(DIVISOES / nome_csv)

    df = df[["path", "class"]].copy()
    df["conjunto"] = conjunto
    df["nome_base"] = df["path"].map(obter_nome_base)

    return df


if __name__ == "__main__":
    treino = preparar_dados("train.csv", "treino")
    validacao = preparar_dados("val.csv", "validacao")

    dados = pd.concat(
        [treino, validacao],
        ignore_index=True
    )

    grupos = (
        dados
        .groupby(["class", "nome_base"])["conjunto"]
        .nunique()
    )

    chaves_suspeitas = grupos[grupos > 1].index

    indice_dados = pd.MultiIndex.from_frame(
        dados[["class", "nome_base"]]
    )

    suspeitas = (
        dados.loc[indice_dados.isin(chaves_suspeitas)]
        .sort_values(["class", "nome_base", "conjunto"])
    )

    print(
        "Grupos com possíveis variantes "
        "entre treino e validação:",
        len(chaves_suspeitas)
    )

    print(
        "Registos envolvidos:",
        len(suspeitas)
    )

    if not suspeitas.empty:
        print("\nPrimeiros exemplos:")
        print(
            suspeitas[
                ["class", "conjunto", "path"]
            ].head(12).to_string(index=False)
        )

    RESULTADOS.mkdir(parents=True, exist_ok=True)

    destino = RESULTADOS / "auditoria_variantes_nomes.csv"

    suspeitas.to_csv(
        destino,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nRelatório guardado em:", destino)
    print("Nenhuma imagem ou divisão foi alterada.")
    print(
        "Esta análise usa nomes; não deteta "
        "todos os duplicados visuais."
    )