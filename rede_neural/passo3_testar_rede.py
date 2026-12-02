# ============================================================
# PASSO 3 - TESTAR A REDE DIRIGINDO (malha fechada)
# ============================================================
# Coloca a rede no lugar do PID e compara os dois nas pistas de
# TESTE (255 a 299), que a rede nunca viu, com as métricas da Parte 1.
# Saída: tabela no terminal e comparacao_rede_pid.png
#
# MODO = "comparar" -> sem janela, PID x rede em todas as pistas de teste
# MODO = "ver"      -> abre a janela 3D e a rede dirige
#
# Rodar: python passo3_testar_rede.py

import numpy as np
import torch
import matplotlib.pyplot as plt
from comum import (PISTAS_TESTE, TEMPO_POR_PASSO, ControladorPID, MontadorDeEntradas,
                   criar_simulador, ler_sensores, como_terminou)
from passo2_treinar_rede import criar_rede

MODO = "comparar"
VELOCIDADE_DESEJADA = 40     # km/h - teste de robustez: troque para 90 (fora do treino)


# ------------------------------------------------------------
# A REDE COMO CONTROLADOR
# ------------------------------------------------------------
class ControladorNeural:

    def __init__(self, arquivo="rede_treinada.pt"):
        salvo = torch.load(arquivo, weights_only=False)
        self.rede = criar_rede()
        self.rede.load_state_dict(salvo["pesos"])
        self.rede.eval()
        self.media = salvo["media"]
        self.desvio = salvo["desvio"]

    def calcular(self, x):
        x_normalizado = (x - self.media) / self.desvio            # mesma normalização do treino
        with torch.no_grad():
            saida = self.rede(torch.tensor(x_normalizado, dtype=torch.float32).unsqueeze(0))
        direcao, acelerador = saida[0].tolist()
        return direcao, acelerador


# ------------------------------------------------------------
# DIRIGIR UMA PISTA COM QUALQUER CONTROLADOR
# ------------------------------------------------------------
def dirigir(simulador, numero_da_pista, controlador):
    simulador.reset(seed=numero_da_pista)
    entradas = MontadorDeEntradas()
    pid = ControladorPID()

    desvios, velocidades, direcoes = [], [], []
    terminou = False
    while not terminou:
        carro = simulador.agent
        x = entradas.montar(carro, VELOCIDADE_DESEJADA)
        desvio, angulo, velocidade = ler_sensores(carro)

        if controlador == "PID":
            direcao, acelerador = pid.calcular(desvio, angulo, VELOCIDADE_DESEJADA - velocidade)
        else:
            direcao, acelerador = controlador.calcular(x)

        entradas.guardar_comando(direcao, acelerador)
        _, _, acabou_a_pista, acabou_o_tempo, informacoes = simulador.step([direcao, acelerador])
        terminou = acabou_a_pista or acabou_o_tempo

        desvios.append(desvio)
        velocidades.append(velocidade)
        direcoes.append(direcao)

    return np.array(desvios), np.array(velocidades), np.array(direcoes), como_terminou(informacoes)


def metricas(desvios, velocidades, direcoes):
    inicio = int(len(velocidades) * 0.3)                       # ignora a arrancada
    return {
        "desvio_rms": np.sqrt(np.mean(desvios ** 2)),
        "desvio_max": np.max(np.abs(desvios)),
        "erro_vel": VELOCIDADE_DESEJADA - np.mean(velocidades[inicio:]),
        "variacao_direcao": np.mean(np.abs(np.diff(direcoes))),  # volante "nervoso"
    }


def modo_comparar():
    simulador = criar_simulador(mostrar_janela=False)
    controladores = {"PID": "PID", "Rede": ControladorNeural()}
    para_o_grafico = {}

    print(f"Pistas de teste: {PISTAS_TESTE.start} a {PISTAS_TESTE.stop - 1} | "
          f"velocidade desejada {VELOCIDADE_DESEJADA} km/h\n")
    print("Controlador | Chegou | Desvio RMS | Desvio máx | Erro vel. | Variação direção")

    for nome, controlador in controladores.items():
        chegou = 0
        todas = []
        for n in PISTAS_TESTE:
            d, v, u, final = dirigir(simulador, n, controlador)
            chegou += final == "chegou"
            todas.append(metricas(d, v, u))
            if n == PISTAS_TESTE.start:
                para_o_grafico[nome] = (d, v, u)
        media = {k: np.mean([m[k] for m in todas]) for k in todas[0]}
        print(f"{nome:11s} | {chegou:3d}/{len(PISTAS_TESTE)} | {media['desvio_rms']:8.3f} m | "
              f"{media['desvio_max']:8.3f} m | {media['erro_vel']:6.2f} km/h | {media['variacao_direcao']:.4f}")

    simulador.close()

    figura, graficos = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for nome, (d, v, u) in para_o_grafico.items():
        tempo = np.arange(len(d)) * TEMPO_POR_PASSO
        graficos[0].plot(tempo, d, label=nome)
        graficos[1].plot(tempo, v, label=nome)
        graficos[2].plot(tempo, u, label=nome, linewidth=0.8)
    graficos[1].axhline(VELOCIDADE_DESEJADA, linestyle="--", color="gray", label="desejada")
    graficos[0].set_ylabel("desvio lateral (m)")
    graficos[1].set_ylabel("velocidade (km/h)")
    graficos[2].set_ylabel("comando de direção")
    graficos[2].set_xlabel("tempo (s)")
    for g in graficos:
        g.grid(alpha=0.3)
        g.legend(loc="upper right", fontsize=8)
    figura.suptitle(f"PID x Rede - pista {PISTAS_TESTE.start} (nunca vista pela rede)")
    figura.tight_layout()
    figura.savefig("comparacao_rede_pid.png", dpi=130)
    print("\nGráfico salvo em comparacao_rede_pid.png")


def modo_ver():
    simulador = criar_simulador(mostrar_janela=True)
    rede = ControladorNeural()
    for n in PISTAS_TESTE:
        d, v, u, final = dirigir(simulador, n, rede)
        print(f"Pista {n}: {final} | desvio RMS {np.sqrt(np.mean(d ** 2)):.2f} m")
    simulador.close()


if __name__ == "__main__":
    if MODO == "ver":
        modo_ver()
    else:
        modo_comparar()
