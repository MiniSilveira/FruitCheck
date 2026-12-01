# -*- coding: utf-8 -*-
"""
Created on Wed Oct  7 23:00:35 2026

@author: minis
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

diretoria = Path("../data/Fruit And Vegetable Diseases Dataset")


history_a = np.load(
    diretoria / "history_a.npy",
    allow_pickle=True
).item()

history_b = np.load(
    diretoria / "history_b.npy",
    allow_pickle=True
).item()

def plot_history(history, model_name, output_name):
    epochs = range(1, len(history["accuracy"]) + 1)

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.plot(
        epochs,
        history["accuracy"],
        marker="o",
        label="Treino"
    )
    plt.plot(
        epochs,
        history["val_accuracy"],
        marker="o",
        label="Validação"
    )
    plt.title(f"Accuracy — {model_name}")
    plt.xlabel("Época")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(
        epochs,
        history["loss"],
        marker="o",
        label="Treino"
    )
    plt.plot(
        epochs,
        history["val_loss"],
        marker="o",
        label="Validação"
    )
    plt.title(f"Loss — {model_name}")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        diretoria / output_name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

plot_history(
    history_a,
    "Modelo A",
    "grafico_treino_modelo_a.png"
)

plot_history(
    history_b,
    "Modelo B",
    "grafico_treino_modelo_b.png"
)

print("Gráficos criados com sucesso.")