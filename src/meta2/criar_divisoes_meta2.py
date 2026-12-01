# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 19:25:09 2026

@author: minis
"""


from pathlib import Path
from itertools import combinations

import pandas as pd
from sklearn.model_selection import train_test_split

from verificar_variantes import preparar_dados
from verificar_caminhos import resolver_caminho


PROJECT_DIR = Path(__file__).resolve().parents[2]
DESTINO = PROJECT_DIR / "data" / "splits_meta2"
SEED = 42


if __name__ == "__main__":
    ficheiros_destino = [
        DESTINO / "train.csv",
        DESTINO / "val.csv",
        DESTINO / "test.csv"
    ]

    if any(caminho.exists() for caminho in ficheiros_destino):
        raise FileExistsError(
            "Já existem CSV em splits_meta2. "
            "A execução foi interrompida para não os sobrescrever."
        )

    dados = pd.concat(
        [
            preparar_dados("train.csv", "treino"),
            preparar_dados("val.csv", "validacao"),
            preparar_dados("test.csv", "teste")
        ],
        ignore_index=True
    )

    if dados[["path", "class"]].isna().any().any():
        raise ValueError("Existem caminhos ou classes em falta.")

    caminhos = dados["path"].map(resolver_caminho)

    inexistentes = [
        caminho for caminho in caminhos
        if not caminho.is_file()
    ]

    if inexistentes:
        raise FileNotFoundError(
            f"Existem {len(inexistentes)} ficheiros não encontrados. "
            f"Exemplo: {inexistentes[0]}"
        )

    dados["path"] = [
        caminho.relative_to(PROJECT_DIR).as_posix()
        for caminho in caminhos
    ]

    if dados["path"].str.casefold().duplicated().any():
        raise ValueError(
            "Existem caminhos repetidos no conjunto completo. "
            "É necessário analisá-los antes de dividir."
        )

    familias = (
        dados[["class", "nome_base"]]
        .drop_duplicates()
        .sort_values(["class", "nome_base"])
        .reset_index(drop=True)
    )

    familias_treino, familias_restantes = train_test_split(
        familias,
        test_size=0.30,
        random_state=SEED,
        stratify=familias["class"]
    )

    familias_val, familias_teste = train_test_split(
        familias_restantes,
        test_size=0.50,
        random_state=SEED,
        stratify=familias_restantes["class"]
    )

    atribuicoes = pd.concat(
        [
            familias_treino.assign(novo_conjunto="train"),
            familias_val.assign(novo_conjunto="val"),
            familias_teste.assign(novo_conjunto="test")
        ],
        ignore_index=True
    )

    dados = dados.merge(
        atribuicoes,
        on=["class", "nome_base"],
        how="left",
        validate="many_to_one"
    )

    if dados["novo_conjunto"].isna().any():
        raise ValueError("Existem imagens sem conjunto atribuído.")

    if (
        dados.groupby(["class", "nome_base"])["novo_conjunto"]
        .nunique()
        .gt(1)
        .any()
    ):
        raise ValueError("Uma família foi atribuída a vários conjuntos.")

    divisoes = {
        nome: dados.loc[
            dados["novo_conjunto"] == nome,
            ["path", "class", "nome_base"]
        ].sort_values(["class", "path"]).reset_index(drop=True)
        for nome in ["train", "val", "test"]
    }

    todas_classes = set(dados["class"])

    for nome, df in divisoes.items():
        if set(df["class"]) != todas_classes:
            raise ValueError(f"Faltam classes no conjunto {nome}.")

    for nome_a, nome_b in combinations(divisoes, 2):
        comuns = (
            set(divisoes[nome_a]["path"].str.casefold()) &
            set(divisoes[nome_b]["path"].str.casefold())
        )

        if comuns:
            raise ValueError(
                f"Existem caminhos comuns entre {nome_a} e {nome_b}."
            )

    if sum(len(df) for df in divisoes.values()) != len(dados):
        raise ValueError("A contagem final de imagens não coincide.")

    DESTINO.mkdir(parents=True, exist_ok=True)

    print("\nResumo das novas divisões:\n")

    for nome, df in divisoes.items():
        df.to_csv(
            DESTINO / f"{nome}.csv",
            index=False,
            encoding="utf-8"
        )

        numero_familias = len(
            df[["class", "nome_base"]].drop_duplicates()
        )

        print(
            f"{nome}: {len(df)} imagens "
            f"({100 * len(df) / len(dados):.2f}%), "
            f"{numero_familias} famílias, "
            f"{df['class'].nunique()} classes"
        )

    print("\nDistribuição de imagens por classe:\n")
    print(
        pd.crosstab(
            dados["class"],
            dados["novo_conjunto"]
        ).to_string()
    )

    print("\nFamílias identificadas comuns entre conjuntos: 0")
    print("CSV guardados em:", DESTINO)
    print("Os CSV originais não foram alterados.")