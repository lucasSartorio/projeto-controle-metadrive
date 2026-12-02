# ============================================================
# PASSO 1 - COLETAR OS DADOS (o PID é o professor)
# ============================================================
# O PID dirige o carro em várias pistas. A cada 0,1 s gravamos:
#   X = as 10 entradas que a rede vai receber
#   Y = o comando que o PID calculou (direção, acelerador)
# No final sai o arquivo dados.npz, que é a "apostila" da rede.
#
# Rodar: python passo1_coletar_dados.py

import time
import numpy as np
from comum import (TOTAL_DE_PISTAS, ControladorPID, MontadorDeEntradas,
                   criar_simulador, ler_sensores, limitar, como_terminou)

# ------------------------------------------------------------
# CONFIGURAÇÕES DA COLETA
# ------------------------------------------------------------
VELOCIDADE_MINIMA = 30       # km/h - cada pista sorteia uma velocidade-alvo
VELOCIDADE_MAXIMA = 80       # entre esses dois valores

# Ruído somado ao comando que VAI PARA O CARRO (não ao que é gravado).
# Faz o carro sair um pouco do centro, e assim a rede vê o PID corrigindo.
RUIDO_DIRECAO = 0.10
RUIDO_ACELERADOR = 0.10

# Quando o PID sai da pista, descartamos os últimos 3 s (30 passos) daquela pista
PASSOS_DESCARTADOS = 30

sorteio = np.random.default_rng(42)          # semente fixa: dá pra repetir a coleta


def coletar_uma_pista(simulador, numero_da_pista, velocidade_desejada):
    simulador.reset(seed=numero_da_pista)
    pid = ControladorPID()
    entradas = MontadorDeEntradas()

    lista_x = []
    lista_y = []
    terminou = False

    while not terminou:
        carro = simulador.agent

        # 1. montar as 10 entradas (X)
        x = entradas.montar(carro, velocidade_desejada)

        # 2. o professor (PID) decide o comando "certo" (Y)
        desvio, angulo, velocidade = ler_sensores(carro)
        direcao, acelerador = pid.calcular(desvio, angulo, velocidade_desejada - velocidade)

        lista_x.append(x)
        lista_y.append([direcao, acelerador])

        # 3. o carro recebe o comando COM ruído
        direcao_aplicada = limitar(direcao + sorteio.normal(0, RUIDO_DIRECAO), -1, 1)
        acelerador_aplicado = limitar(acelerador + sorteio.normal(0, RUIDO_ACELERADOR), -1, 1)
        entradas.guardar_comando(direcao_aplicada, acelerador_aplicado)

        _, _, acabou_a_pista, acabou_o_tempo, informacoes = simulador.step(
            [direcao_aplicada, acelerador_aplicado])
        terminou = acabou_a_pista or acabou_o_tempo

    return np.array(lista_x), np.array(lista_y, dtype=np.float32), como_terminou(informacoes)


def main():
    simulador = criar_simulador(mostrar_janela=False)

    todos_x, todos_y, todas_pistas = [], [], []
    descartadas = []
    inicio = time.time()

    for numero_da_pista in range(TOTAL_DE_PISTAS):
        velocidade_desejada = sorteio.uniform(VELOCIDADE_MINIMA, VELOCIDADE_MAXIMA)
        x, y, final = coletar_uma_pista(simulador, numero_da_pista, velocidade_desejada)

        if final != "chegou":
            # o professor errou no final: jogamos fora os últimos 3 s (os comandos que
            # levaram o carro para fora) e aproveitamos o resto da pista, que foi bem dirigido
            descartadas.append(numero_da_pista)
            x = x[:-PASSOS_DESCARTADOS]
            y = y[:-PASSOS_DESCARTADOS]

        if len(x) > 0:
            todos_x.append(x)
            todos_y.append(y)
            todas_pistas.append(np.full(len(x), numero_da_pista))

        if numero_da_pista % 10 == 0:
            amostras = sum(len(a) for a in todos_x)
            print(f"pista {numero_da_pista:3d}/{TOTAL_DE_PISTAS} | {velocidade_desejada:4.0f} km/h | "
                  f"{final:15s} | {amostras:7d} amostras | {time.time() - inicio:5.0f} s")

    simulador.close()

    X = np.concatenate(todos_x)
    Y = np.concatenate(todos_y)
    pista = np.concatenate(todas_pistas)
    np.savez("dados.npz", X=X, Y=Y, pista=pista)

    print()
    print(f"Amostras gravadas: {len(X)}")
    print(f"Pistas em que o PID saiu antes do fim: {len(descartadas)} de {TOTAL_DE_PISTAS} "
          f"(últimos 3 s descartados)")
    print("Arquivo salvo: dados.npz")


if __name__ == "__main__":
    main()
