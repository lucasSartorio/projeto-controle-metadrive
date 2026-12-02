# ============================================================
# PASSO 2 - TREINAR A REDE NEURAL
# ============================================================
# Lê dados.npz (do passo 1), separa treino/validação por pista,
# normaliza, treina a rede 10 -> 64 -> 64 -> 2 com Adam + MSE e
# para sozinho com early stopping.
# Saídas: rede_treinada.pt e curvas_de_perda.png
#
# Rodar: python passo2_treinar_rede.py

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from comum import PISTAS_TREINO, PISTAS_VALIDACAO

torch.manual_seed(0)

# ------------------------------------------------------------
# HIPERPARÂMETROS (slide 3 e 4)
# ------------------------------------------------------------
NEURONIOS_OCULTOS = 64
TAXA_DE_APRENDIZADO = 0.001
WEIGHT_DECAY = 0.0001        # regularização L2
DROPOUT = 0.0                # ligar 0.1 se a validação descolar do treino
TAMANHO_DO_BATCH = 256
MAXIMO_DE_EPOCAS = 150
PACIENCIA = 15               # early stopping: épocas sem melhora antes de parar
PESO_DIRECAO = 2.0           # erro no volante pesa o dobro
PESO_ACELERADOR = 1.0


# ------------------------------------------------------------
# A REDE
# ------------------------------------------------------------
def criar_rede():
    return nn.Sequential(
        nn.Linear(10, NEURONIOS_OCULTOS),                # camada oculta 1: W1 (10x64) + b1
        nn.ReLU(),
        nn.Dropout(DROPOUT),
        nn.Linear(NEURONIOS_OCULTOS, NEURONIOS_OCULTOS), # camada oculta 2: W2 (64x64) + b2
        nn.ReLU(),
        nn.Dropout(DROPOUT),
        nn.Linear(NEURONIOS_OCULTOS, 2),                 # saída: W3 (64x2) + b3
        nn.Tanh(),                                       # comando sempre entre -1 e +1
    )


def perda_ponderada(previsto, correto):
    """MSE da direção vale o dobro do MSE do acelerador."""
    erro_direcao = ((previsto[:, 0] - correto[:, 0]) ** 2).mean()
    erro_acelerador = ((previsto[:, 1] - correto[:, 1]) ** 2).mean()
    return PESO_DIRECAO * erro_direcao + PESO_ACELERADOR * erro_acelerador


def main():
    # ---------- 1. carregar e separar POR PISTA ----------
    dados = np.load("dados.npz")
    X, Y, pista = dados["X"], dados["Y"], dados["pista"]

    eh_treino = np.isin(pista, list(PISTAS_TREINO))
    eh_validacao = np.isin(pista, list(PISTAS_VALIDACAO))
    X_treino, Y_treino = X[eh_treino], Y[eh_treino]
    X_val, Y_val = X[eh_validacao], Y[eh_validacao]
    print(f"Treino: {len(X_treino)} amostras | Validação: {len(X_val)} amostras")

    # ---------- 2. normalizar com estatísticas SÓ do treino ----------
    media = X_treino.mean(axis=0)
    desvio = X_treino.std(axis=0) + 1e-6
    X_treino = (X_treino - media) / desvio
    X_val = (X_val - media) / desvio

    X_treino, Y_treino = torch.tensor(X_treino), torch.tensor(Y_treino)
    X_val, Y_val = torch.tensor(X_val), torch.tensor(Y_val)

    # ---------- 3. rede, otimizador ----------
    rede = criar_rede()
    total = sum(p.numel() for p in rede.parameters())
    print(f"Parâmetros aprendidos (pesos + bias): {total}")

    otimizador = torch.optim.Adam(rede.parameters(), lr=TAXA_DE_APRENDIZADO, weight_decay=WEIGHT_DECAY)
    # reduz a taxa pela metade depois de 5 épocas sem melhora
    reduz_taxa = torch.optim.lr_scheduler.ReduceLROnPlateau(otimizador, factor=0.5, patience=5)

    # ---------- 4. laço de treino ----------
    historico_treino, historico_val = [], []
    melhor_perda = float("inf")
    melhor_epoca = 0
    melhores_pesos = None

    for epoca in range(1, MAXIMO_DE_EPOCAS + 1):
        rede.train()
        ordem = torch.randperm(len(X_treino))          # embaralha a cada época
        soma, n = 0.0, 0
        for i in range(0, len(ordem), TAMANHO_DO_BATCH):
            indices = ordem[i:i + TAMANHO_DO_BATCH]
            previsto = rede(X_treino[indices])         # forward: a rede chuta
            perda = perda_ponderada(previsto, Y_treino[indices])
            otimizador.zero_grad()
            perda.backward()                           # backpropagation: calcula os gradientes
            otimizador.step()                          # Adam ajusta pesos e bias
            soma += perda.item() * len(indices)
            n += len(indices)
        perda_treino = soma / n

        rede.eval()
        with torch.no_grad():
            perda_val = perda_ponderada(rede(X_val), Y_val).item()
        reduz_taxa.step(perda_val)

        historico_treino.append(perda_treino)
        historico_val.append(perda_val)

        if perda_val < melhor_perda:
            melhor_perda = perda_val
            melhor_epoca = epoca
            melhores_pesos = {k: v.clone() for k, v in rede.state_dict().items()}

        if epoca % 5 == 0 or epoca == 1:
            print(f"época {epoca:3d} | perda treino {perda_treino:.5f} | perda validação {perda_val:.5f} "
                  f"| taxa {otimizador.param_groups[0]['lr']:.5f}")

        # ---------- early stopping ----------
        if epoca - melhor_epoca >= PACIENCIA:
            print(f"Early stopping na época {epoca}: validação não melhora desde a época {melhor_epoca}")
            break

    # volta para os melhores pesos e salva junto com a normalização
    rede.load_state_dict(melhores_pesos)
    torch.save({"pesos": melhores_pesos, "media": media, "desvio": desvio,
                "neuronios": NEURONIOS_OCULTOS}, "rede_treinada.pt")
    print(f"Melhor época: {melhor_epoca} | perda de validação: {melhor_perda:.5f}")
    print("Rede salva em rede_treinada.pt")

    # ---------- 5. curvas de perda ----------
    epocas = range(1, len(historico_treino) + 1)
    plt.figure(figsize=(8, 4.5))
    plt.plot(epocas, historico_treino, label="treino")
    plt.plot(epocas, historico_val, label="validação")
    plt.axvline(melhor_epoca, color="gray", linestyle="--", label=f"melhor época ({melhor_epoca})")
    plt.yscale("log")
    plt.xlabel("época")
    plt.ylabel("perda (MSE ponderada)")
    plt.title("Curvas de perda")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("curvas_de_perda.png", dpi=130)
    print("Gráfico salvo em curvas_de_perda.png")


if __name__ == "__main__":
    main()
