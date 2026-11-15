# Controle PID de um carro no MetaDrive
# Objetivo: manter o carro no centro da faixa e na velocidade desejada.
#
# Como usar:
#   1. Escolha o MODO lá embaixo ("ver" ou "comparar")
#   2. Rode: python controle_carro_pid.py

import numpy as np
import matplotlib.pyplot as plt
from metadrive.envs import MetaDriveEnv
from metadrive.utils.math import wrap_to_pi


# ============================================================
# CONFIGURAÇÕES
# ============================================================

MODO = "ver"                 # "ver" = abre a janela | "comparar" = compara P, PD e PID
VELOCIDADE_DESEJADA = 40     # km/h
QUANTIDADE_DE_PISTAS = 10
TEMPO_POR_PASSO = 0.1        # segundos entre uma decisão e outra


# ============================================================
# CLASSE PID
# ============================================================

class PID:

    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.soma_dos_erros = 0      # usado no termo I
        self.erro_anterior = 0       # usado no termo D
        self.primeira_vez = True

    def zerar(self):
        self.soma_dos_erros = 0
        self.erro_anterior = 0
        self.primeira_vez = True

    def calcular(self, erro):
        # Termo P: proporcional ao erro atual
        termo_p = self.kp * erro

        # Termo I: soma do erro ao longo do tempo
        self.soma_dos_erros = self.soma_dos_erros + erro * TEMPO_POR_PASSO

        # limita a soma para ela não crescer sem parar (anti-windup)
        if self.soma_dos_erros > 10:
            self.soma_dos_erros = 10
        if self.soma_dos_erros < -10:
            self.soma_dos_erros = -10

        termo_i = self.ki * self.soma_dos_erros

        # Termo D: quanto o erro mudou desde o último passo
        if self.primeira_vez:
            variacao_do_erro = 0
            self.primeira_vez = False
        else:
            variacao_do_erro = (erro - self.erro_anterior) / TEMPO_POR_PASSO

        termo_d = self.kd * variacao_do_erro

        self.erro_anterior = erro

        return termo_p + termo_i + termo_d


# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================

def limitar(valor, minimo, maximo):
    if valor > maximo:
        return maximo
    if valor < minimo:
        return minimo
    return valor


def ler_sensores(carro):
    faixa = carro.navigation.current_lane

    # posição do carro em relação à faixa
    distancia_percorrida, desvio_lateral = faixa.local_coordinates(carro.position)

    # direção da faixa 1 metro à frente do carro
    angulo_da_faixa = faixa.heading_theta_at(distancia_percorrida + 1)
    angulo_do_carro = carro.heading_theta
    erro_de_angulo = wrap_to_pi(angulo_da_faixa - angulo_do_carro)

    velocidade = carro.speed_km_h

    return desvio_lateral, erro_de_angulo, velocidade


def criar_simulador(mostrar_janela):
    configuracao = {
        "use_render": mostrar_janela,
        "map": 7,                                # pista com 7 trechos gerados automaticamente
        "num_scenarios": QUANTIDADE_DE_PISTAS,
        "start_seed": 0,
        "traffic_density": 0,                    # sem outros carros
        "horizon": 2000,                         # máximo de passos por pista
        "log_level": 50,                         # esconde mensagens do MetaDrive
    }
    return MetaDriveEnv(configuracao)


# ============================================================
# DIRIGIR UMA PISTA
# ============================================================

def dirigir_uma_pista(simulador, numero_da_pista, pid_angulo, pid_lateral, pid_velocidade):
    simulador.reset(seed=numero_da_pista)

    pid_angulo.zerar()
    pid_lateral.zerar()
    pid_velocidade.zerar()

    lista_desvio = []
    lista_velocidade = []
    lista_direcao = []

    terminou = False

    while not terminou:
        carro = simulador.agent

        # 1. ler os sensores
        desvio_lateral, erro_de_angulo, velocidade = ler_sensores(carro)

        # 2. calcular os comandos com os PIDs
        direcao = pid_angulo.calcular(erro_de_angulo) + pid_lateral.calcular(desvio_lateral)

        erro_de_velocidade = VELOCIDADE_DESEJADA - velocidade
        acelerador = pid_velocidade.calcular(erro_de_velocidade)

        # 3. respeitar os limites do volante e do acelerador (-1 a 1)
        direcao = limitar(direcao, -1, 1)
        acelerador = limitar(acelerador, -1, 1)

        # 4. mandar o comando pro carro
        resultado = simulador.step([direcao, acelerador])
        acabou_a_pista = resultado[2]
        acabou_o_tempo = resultado[3]
        informacoes = resultado[4]

        # guardar os valores para analisar depois
        lista_desvio.append(desvio_lateral)
        lista_velocidade.append(velocidade)
        lista_direcao.append(direcao)

        if acabou_a_pista or acabou_o_tempo:
            terminou = True

    if informacoes.get("arrive_dest"):
        como_terminou = "chegou"
    elif informacoes.get("out_of_road"):
        como_terminou = "saiu da pista"
    elif informacoes.get("crash"):
        como_terminou = "bateu"
    else:
        como_terminou = "tempo esgotado"

    return lista_desvio, lista_velocidade, lista_direcao, como_terminou


def calcular_resultados(lista_desvio, lista_velocidade):
    desvios = np.array(lista_desvio)
    velocidades = np.array(lista_velocidade)

    # ignora os primeiros 30% (fase em que o carro ainda está acelerando)
    inicio = int(len(velocidades) * 0.3)
    velocidades_em_regime = velocidades[inicio:]

    desvio_medio = np.sqrt(np.mean(desvios ** 2))       # RMS do desvio lateral
    desvio_maximo = np.max(np.abs(desvios))
    velocidade_media = np.mean(velocidades_em_regime)
    erro_de_velocidade = VELOCIDADE_DESEJADA - velocidade_media

    return desvio_medio, desvio_maximo, velocidade_media, erro_de_velocidade


# ============================================================
# MODO "VER": abre a janela e o PID dirige
# ============================================================

def modo_ver():
    simulador = criar_simulador(mostrar_janela=True)

    pid_angulo = PID(kp=1.7, ki=0.1, kd=0.35)
    pid_lateral = PID(kp=0.3, ki=0.02, kd=0.005)
    pid_velocidade = PID(kp=0.08, ki=0.03, kd=0)

    for numero_da_pista in range(QUANTIDADE_DE_PISTAS):
        desvios, velocidades, direcoes, como_terminou = dirigir_uma_pista(
            simulador, numero_da_pista, pid_angulo, pid_lateral, pid_velocidade
        )
        desvio_medio, desvio_maximo, velocidade_media, erro_v = calcular_resultados(desvios, velocidades)

        print(f"Pista {numero_da_pista}: {como_terminou}")
        print(f"   desvio médio = {desvio_medio:.2f} m | velocidade média = {velocidade_media:.1f} km/h")

    simulador.close()


# ============================================================
# MODO "COMPARAR": testa P, PD e PID nas mesmas pistas
# ============================================================

def modo_comparar():
    simulador = criar_simulador(mostrar_janela=False)

    # ganhos de cada controlador: (kp, ki, kd)
    controladores = {
        "P": {
            "angulo":     (1.7, 0, 0),
            "lateral":    (0.3, 0, 0),
            "velocidade": (0.08, 0, 0),
        },
        "PD": {
            "angulo":     (1.7, 0, 0.35),
            "lateral":    (0.3, 0, 0.005),
            "velocidade": (0.08, 0, 0),
        },
        "PID": {
            "angulo":     (1.7, 0.1, 0.35),
            "lateral":    (0.3, 0.02, 0.005),
            "velocidade": (0.08, 0.03, 0),
        },
    }

    dados_para_grafico = {}

    print("Controlador | Chegou | Saiu | Desvio médio | Desvio máx | Vel. média | Erro vel.")

    for nome, ganhos in controladores.items():
        kp, ki, kd = ganhos["angulo"]
        pid_angulo = PID(kp, ki, kd)

        kp, ki, kd = ganhos["lateral"]
        pid_lateral = PID(kp, ki, kd)

        kp, ki, kd = ganhos["velocidade"]
        pid_velocidade = PID(kp, ki, kd)

        quantas_chegaram = 0
        quantas_sairam = 0
        todos_desvios_medios = []
        todos_desvios_maximos = []
        todas_velocidades_medias = []
        todos_erros_de_velocidade = []

        for numero_da_pista in range(QUANTIDADE_DE_PISTAS):
            desvios, velocidades, direcoes, como_terminou = dirigir_uma_pista(
                simulador, numero_da_pista, pid_angulo, pid_lateral, pid_velocidade
            )

            if como_terminou == "chegou":
                quantas_chegaram += 1
            if como_terminou == "saiu da pista":
                quantas_sairam += 1

            desvio_medio, desvio_maximo, velocidade_media, erro_v = calcular_resultados(desvios, velocidades)
            todos_desvios_medios.append(desvio_medio)
            todos_desvios_maximos.append(desvio_maximo)
            todas_velocidades_medias.append(velocidade_media)
            todos_erros_de_velocidade.append(erro_v)

            # guarda a pista 0 de cada controlador para o gráfico
            if numero_da_pista == 0:
                dados_para_grafico[nome] = (desvios, velocidades, direcoes)

        print(f"{nome:11s} | "
              f"{quantas_chegaram:3d}/{QUANTIDADE_DE_PISTAS:<2d} | "
              f"{quantas_sairam:4d} | "
              f"{np.mean(todos_desvios_medios):10.3f} m | "
              f"{np.mean(todos_desvios_maximos):8.3f} m | "
              f"{np.mean(todas_velocidades_medias):6.1f} km/h | "
              f"{np.mean(todos_erros_de_velocidade):5.2f}")

    simulador.close()

    desenhar_grafico(dados_para_grafico)


def desenhar_grafico(dados_para_grafico):
    figura, graficos = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

    for nome, (desvios, velocidades, direcoes) in dados_para_grafico.items():
        tempo = np.arange(len(desvios)) * TEMPO_POR_PASSO
        graficos[0].plot(tempo, desvios, label=nome)
        graficos[1].plot(tempo, velocidades, label=nome)
        graficos[2].plot(tempo, direcoes, label=nome, linewidth=0.8)

    graficos[1].axhline(VELOCIDADE_DESEJADA, linestyle="--", color="gray", label="desejada")

    graficos[0].set_ylabel("desvio lateral (m)")
    graficos[1].set_ylabel("velocidade (km/h)")
    graficos[2].set_ylabel("comando de direção")
    graficos[2].set_xlabel("tempo (s)")

    for grafico in graficos:
        grafico.grid(alpha=0.3)
        grafico.legend(loc="upper right", fontsize=8)

    figura.suptitle(f"P vs PD vs PID - pista 0 - velocidade desejada {VELOCIDADE_DESEJADA} km/h")
    figura.tight_layout()
    figura.savefig("comparacao_pid.png", dpi=130)
    print("Gráfico salvo em comparacao_pid.png")


# ============================================================
# INÍCIO DO PROGRAMA
# ============================================================

if MODO == "ver":
    modo_ver()
else:
    modo_comparar()
