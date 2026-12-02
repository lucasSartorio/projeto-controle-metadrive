# ============================================================
# comum.py - partes usadas pelos 3 passos
# ============================================================
# Aqui ficam: as configurações, o PID (o mesmo da Parte 1),
# a criação do simulador e a leitura das 10 entradas da rede.

import numpy as np
from metadrive.envs import MetaDriveEnv
from metadrive.utils.math import wrap_to_pi


# ============================================================
# CONFIGURAÇÕES
# ============================================================

TEMPO_POR_PASSO = 0.1        # segundos entre uma decisão e outra (10 Hz)
TOTAL_DE_PISTAS = 300        # pistas 0 a 299

# separação POR PISTA (slide 4)
PISTAS_TREINO = range(0, 210)        # 70 %
PISTAS_VALIDACAO = range(210, 255)   # 15 %
PISTAS_TESTE = range(255, 300)       # 15 %

NOMES_DAS_ENTRADAS = [
    "desvio lateral (m)",
    "variação do desvio (m/s)",
    "erro de ângulo (rad)",
    "variação do ângulo (rad/s)",
    "velocidade (km/h)",
    "erro de velocidade (km/h)",
    "curvatura a 10 m (1/m)",
    "curvatura a 25 m (1/m)",
    "direção anterior",
    "acelerador anterior",
]
NOMES_DAS_SAIDAS = ["direção", "acelerador"]


# ============================================================
# PID (igual ao do controle_carro_pid.py)
# ============================================================

class PID:

    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.zerar()

    def zerar(self):
        self.soma_dos_erros = 0
        self.erro_anterior = 0
        self.primeira_vez = True

    def calcular(self, erro):
        termo_p = self.kp * erro

        self.soma_dos_erros = self.soma_dos_erros + erro * TEMPO_POR_PASSO
        self.soma_dos_erros = limitar(self.soma_dos_erros, -10, 10)   # anti-windup
        termo_i = self.ki * self.soma_dos_erros

        if self.primeira_vez:
            variacao_do_erro = 0
            self.primeira_vez = False
        else:
            variacao_do_erro = (erro - self.erro_anterior) / TEMPO_POR_PASSO
        termo_d = self.kd * variacao_do_erro

        self.erro_anterior = erro
        return termo_p + termo_i + termo_d


class ControladorPID:
    """Os 3 PIDs da Parte 1 juntos. Recebe as leituras e devolve [direção, acelerador]."""

    def __init__(self):
        self.pid_angulo = PID(kp=1.7, ki=0.1, kd=0.35)
        self.pid_lateral = PID(kp=0.3, ki=0.02, kd=0.005)
        self.pid_velocidade = PID(kp=0.08, ki=0.03, kd=0)

    def zerar(self):
        self.pid_angulo.zerar()
        self.pid_lateral.zerar()
        self.pid_velocidade.zerar()

    def calcular(self, desvio_lateral, erro_de_angulo, erro_de_velocidade):
        direcao = self.pid_angulo.calcular(erro_de_angulo) + self.pid_lateral.calcular(desvio_lateral)
        acelerador = self.pid_velocidade.calcular(erro_de_velocidade)
        return limitar(direcao, -1, 1), limitar(acelerador, -1, 1)


# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================

def limitar(valor, minimo, maximo):
    return max(minimo, min(maximo, valor))


def criar_simulador(mostrar_janela=False):
    configuracao = {
        "use_render": mostrar_janela,
        "map": 7,                          # mesma pista da Parte 1: 7 trechos
        "num_scenarios": TOTAL_DE_PISTAS,
        "start_seed": 0,
        "traffic_density": 0,
        "horizon": 2000,
        "log_level": 50,
    }
    return MetaDriveEnv(configuracao)


def proxima_faixa_da_rota(carro, faixa):
    """Devolve a faixa que vem depois de 'faixa' no caminho que o carro vai seguir."""
    rota = carro.navigation.checkpoints              # lista de nós da rota
    grafo = carro.navigation.map.road_network.graph
    inicio, fim, numero = faixa.index
    for k in range(len(rota) - 1):
        if rota[k] == fim and k + 1 < len(rota):
            faixas_seguintes = grafo[rota[k]][rota[k + 1]]
            return faixas_seguintes[min(numero, len(faixas_seguintes) - 1)]
    return None                                      # fim da rota


def angulo_da_pista_a_frente(carro, distancia):
    """Direção (rad) da pista 'distancia' metros à frente do carro, seguindo a rota."""
    faixa = carro.navigation.current_lane
    posicao_na_faixa, _ = faixa.local_coordinates(carro.position)
    falta = distancia
    while posicao_na_faixa + falta > faixa.length:
        falta = falta - (faixa.length - posicao_na_faixa)
        proxima = proxima_faixa_da_rota(carro, faixa)
        if proxima is None:                          # acabou a rota: estende a última faixa
            return faixa.heading_theta_at(faixa.length + falta)
        faixa = proxima
        posicao_na_faixa = 0
    return faixa.heading_theta_at(posicao_na_faixa + falta)


def curvatura_a_frente(carro, distancia):
    """Curvatura ≈ quanto a direção da pista muda por metro, perto de 'distancia' m à frente."""
    antes = angulo_da_pista_a_frente(carro, distancia - 2)
    depois = angulo_da_pista_a_frente(carro, distancia + 2)
    return wrap_to_pi(depois - antes) / 4.0


def ler_sensores(carro):
    """Os 3 sensores da Parte 1."""
    faixa = carro.navigation.current_lane
    distancia_percorrida, desvio_lateral = faixa.local_coordinates(carro.position)
    angulo_da_faixa = faixa.heading_theta_at(distancia_percorrida + 1)
    erro_de_angulo = wrap_to_pi(angulo_da_faixa - carro.heading_theta)
    return desvio_lateral, erro_de_angulo, carro.speed_km_h


class MontadorDeEntradas:
    """Monta o vetor X com as 10 entradas da rede.
    Precisa lembrar do passo anterior para calcular as variações e os comandos anteriores."""

    def zerar(self):
        self.desvio_anterior = None
        self.angulo_anterior = None
        self.direcao_anterior = 0.0
        self.acelerador_anterior = 0.0

    def __init__(self):
        self.zerar()

    def montar(self, carro, velocidade_desejada):
        desvio, angulo, velocidade = ler_sensores(carro)

        if self.desvio_anterior is None:             # primeiro passo da pista
            variacao_desvio = 0.0
            variacao_angulo = 0.0
        else:
            variacao_desvio = (desvio - self.desvio_anterior) / TEMPO_POR_PASSO
            variacao_angulo = wrap_to_pi(angulo - self.angulo_anterior) / TEMPO_POR_PASSO
        self.desvio_anterior = desvio
        self.angulo_anterior = angulo

        x = [
            desvio,
            variacao_desvio,
            angulo,
            variacao_angulo,
            velocidade,
            velocidade_desejada - velocidade,
            curvatura_a_frente(carro, 10),
            curvatura_a_frente(carro, 25),
            self.direcao_anterior,
            self.acelerador_anterior,
        ]
        return np.array(x, dtype=np.float32)

    def guardar_comando(self, direcao, acelerador):
        """Chamar depois de mandar o comando ao carro: vira 'comando anterior' no próximo passo."""
        self.direcao_anterior = direcao
        self.acelerador_anterior = acelerador


def como_terminou(informacoes):
    if informacoes.get("arrive_dest"):
        return "chegou"
    if informacoes.get("out_of_road"):
        return "saiu da pista"
    if informacoes.get("crash"):
        return "bateu"
    return "tempo esgotado"
