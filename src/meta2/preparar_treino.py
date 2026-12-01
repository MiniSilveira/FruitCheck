from pathlib import Path
import tensorflow as tf

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
ORIGEM = PROJECT_DIR / "data" / "splits_meta2"
DESTINO = PROJECT_DIR / "data" / "splits_meta3"

ALVO_POR_CLASSE = 430
SEED = 42
COLUNAS = ["path", "class", "nome_base"]


def ler_divisao(nome):
    df = pd.read_csv(ORIGEM / f"{nome}.csv")
    if not set(COLUNAS).issubset(df.columns):
        raise ValueError(f"Faltam colunas em {nome}.csv")
    if df.empty or df[COLUNAS].isna().any().any():
        raise ValueError(f"{nome}.csv vazio ou com valores em falta")
    return df


def caminho_absoluto(caminho):
    return PROJECT_DIR / Path(str(caminho).replace("\\", "/"))


def verificar(treino, validacao, teste):
    conjuntos = {"treino": treino, "validacao": validacao, "teste": teste}

    classes = set(treino["class"])
    for nome, df in conjuntos.items():
        if set(df["class"]) != classes:
            raise ValueError(f"Classes de {nome} diferentes do treino")

    for nome, df in conjuntos.items():
        em_falta = sum(not caminho_absoluto(c).exists() for c in df["path"])
        if em_falta:
            raise FileNotFoundError(f"{nome}: {em_falta} imagens não encontradas")

    familias = {
        nome: set(df["class"] + "||" + df["nome_base"].astype(str))
        for nome, df in conjuntos.items()
    }
    caminhos = {nome: set(df["path"]) for nome, df in conjuntos.items()}

    pares = [("treino", "validacao"), ("treino", "teste"), ("validacao", "teste")]
    for a, b in pares:
        if familias[a] & familias[b]:
            raise ValueError(f"Famílias partilhadas entre {a} e {b}")
        if caminhos[a] & caminhos[b]:
            raise ValueError(f"Imagens partilhadas entre {a} e {b}")

    print("Verificação concluída: sem sobreposição e todos os ficheiros existem.")


def balancear(treino):
    partes = []

    for _, grupo in treino.groupby("class"):
        grupo = grupo.sample(frac=1, random_state=SEED).reset_index(drop=True)
        n = len(grupo)

        if n >= ALVO_POR_CLASSE:
            parte = grupo.iloc[:ALVO_POR_CLASSE].copy()
            parte["copia"] = 0
        else:
            originais = grupo.copy()
            originais["copia"] = 0
            falta = ALVO_POR_CLASSE - n
            copias = grupo.iloc[[i % n for i in range(falta)]].copy()
            copias["copia"] = 1
            parte = pd.concat([originais, copias])

        partes.append(parte)

    resultado = pd.concat(partes)
    return resultado.sample(frac=1, random_state=SEED).reset_index(drop=True)


def main():
    treino = ler_divisao("train")
    validacao = ler_divisao("val")
    teste = ler_divisao("test")

    print(f"Treino: {len(treino)} | Validação: {len(validacao)} | Teste: {len(teste)}")
    print(tf.config.list_physical_devices("GPU"))
    verificar(treino, validacao, teste)

    balanceado = balancear(treino)

    antes = treino["class"].value_counts().rename("antes")
    depois = balanceado["class"].value_counts().rename("depois")
    copias = balanceado.groupby("class")["copia"].sum().rename("copias")
    resumo = pd.concat([antes, depois, copias], axis=1).sort_values("antes")

    print("\n", resumo.to_string())
    print("\nTotal balanceado:", len(balanceado))

    DESTINO.mkdir(parents=True, exist_ok=True)
    ficheiro = DESTINO / "train_balanceado.csv"
    ficheiro_resumo = DESTINO / "resumo_balanceamento.csv"

    for f in (ficheiro, ficheiro_resumo):
        if f.exists():
            raise FileExistsError(f"{f} já existe; apaga-o ou muda o destino")

    balanceado.to_csv(ficheiro, index=False)
    resumo.to_csv(ficheiro_resumo)
    print("Ficheiros guardados em", DESTINO)


if __name__ == "__main__":
    main()