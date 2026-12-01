# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 19:21:35 2026

@author: minis
"""


import pandas as pd

from verificar_variantes import preparar_dados


if __name__ == "__main__":
    dados = pd.concat(
        [
            preparar_dados("train.csv", "treino"),
            preparar_dados("val.csv", "validacao"),
            preparar_dados("test.csv", "teste")
        ],
        ignore_index=True
    )

    if dados[["path", "class"]].isna().any().any():
        raise ValueError(
            "Existem caminhos ou classes em falta."
        )

    resumo = (
        dados
        .groupby("class")
        .agg(
            imagens=("path", "size"),
            familias_por_nome=("nome_base", "nunique")
        )
        .sort_index()
    )

    conjuntos_por_familia = (
        dados
        .groupby(["class", "nome_base"])["conjunto"]
        .nunique()
    )

    print("\nImagens e famílias identificadas por classe:\n")
    print(resumo.to_string())

    print("\nTotal de imagens:", len(dados))
    print(
        "Total de famílias identificadas:",
        len(conjuntos_por_familia)
    )

    print(
        "Famílias presentes em mais de um conjunto:",
        int((conjuntos_por_familia > 1).sum())
    )

    print(
        "\nMenor número de famílias numa classe:",
        int(resumo["familias_por_nome"].min())
    )

    print(
        "\nA identificação usa o nome-base, "
        "removendo os prefixos de rotação conhecidos."
    )
    print(
        "Não garante a deteção de todos os "
        "duplicados ou variantes com outros nomes."
    )
    print("Nenhuma divisão foi alterada.")