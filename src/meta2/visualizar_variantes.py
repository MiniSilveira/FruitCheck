# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 19:16:14 2026

@author: minis
"""


from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps


PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTADOS = PROJECT_DIR / "resultados_meta2"
BASE_CAMINHOS = PROJECT_DIR / "src"


def resolver_caminho(valor):
    caminho = Path(str(valor).replace("\\", "/"))

    if not caminho.is_absolute():
        caminho = BASE_CAMINHOS / caminho

    return caminho.resolve()


if __name__ == "__main__":
    auditoria = pd.read_csv(
        RESULTADOS / "auditoria_variantes_nomes.csv"
    )

    if auditoria.empty:
        raise SystemExit("Não existem grupos para visualizar.")

    grupos = auditoria.groupby(
        ["class", "nome_base"],
        sort=True
    )

    RESULTADOS.mkdir(parents=True, exist_ok=True)

    for numero, ((classe, nome_base), grupo) in enumerate(
        grupos,
        start=1
    ):
        if numero > 3:
            break

        exemplos = pd.concat(
            [
                grupo[grupo["conjunto"] == "treino"].head(2),
                grupo[grupo["conjunto"] == "validacao"].head(2)
            ]
        )

        figura, eixos = plt.subplots(
            1,
            len(exemplos),
            figsize=(5 * len(exemplos), 5),
            squeeze=False
        )

        for eixo, (_, linha) in zip(
            eixos[0],
            exemplos.iterrows()
        ):
            caminho = resolver_caminho(linha["path"])

            with Image.open(caminho) as imagem:
                imagem = ImageOps.exif_transpose(imagem)
                eixo.imshow(imagem.convert("RGB"))

            eixo.set_title(linha["conjunto"])
            eixo.axis("off")

        figura.suptitle(
            f"{classe}\n{nome_base}",
            fontsize=10
        )

        figura.tight_layout()

        destino = (
            RESULTADOS /
            f"inspecao_variantes_{numero}.png"
        )

        figura.savefig(
            destino,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(figura)
        print("Imagem de comparação guardada:", destino)

    print("\nNenhuma divisão ou imagem original foi alterada.")