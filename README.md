# Relatório N2-1 – Controle PID de veículo no MetaDrive

**Integrantes:** Lucas Sartorio, Nathalia de Mattos, Matheus Emanoel e Mylenna

**Proposta do projeto:** desenvolver e comparar estratégias de controle para fazer um veículo percorrer pistas geradas automaticamente pelo MetaDrive, mantendo-se dentro da faixa de rodagem e atingindo uma velocidade desejada com segurança.

## 1. Por que o grupo escolheu esse ambiente?

O **MetaDrive** foi escolhido pelos seguintes motivos:

- **Problema de controle real e fácil de visualizar.** Manter um carro na faixa e na velocidade certa é o que sistemas comerciais de assistência ao motorista fazem (manutenção de faixa e piloto automático adaptativo). O resultado aparece na tela: dá para ver o carro fazendo a curva ou saindo da pista.
- **Pistas geradas automaticamente.** O MetaDrive monta cada pista sorteando e encaixando trechos (retas, curvas, rotatórias, cruzamentos, entradas de rodovia). Assim o controlador é testado em várias situações diferentes, não só em uma pista decorada. Cada pista é identificada por um número (seed), então a mesma pista pode ser repetida para comparar controladores em condições idênticas.
- **Duas malhas de controle ao mesmo tempo.** O carro exige controle lateral (direção) e longitudinal (acelerador e freio), o que permite estudar o PID em dois tipos de planta diferentes.
- **Física realista e roda em notebook comum.** O simulador usa um motor de física (Bullet) com pneus, massa e inércia, e mesmo assim roda sem placa de vídeo dedicada. Também pode rodar sem janela, o que deixa as comparações em lote rápidas.
- **Acesso direto aos dados.** Pelo Python temos acesso à geometria exata da faixa e ao estado do veículo, o que facilita montar os sensores e medir o desempenho.

Outras opções foram descartadas por motivos práticos: o CARLA exige placa de vídeo; o SUMO e o CityFlow controlam semáforos, e não a dinâmica de um veículo; o highway-env usa um modelo de carro simplificado demais para estudar a sintonia do PID.

## 2. O que vai ser medido (sensores) e o que vai ser comandado (atuadores)?

### Sensores

A cada passo de controle (**0,1 s**, ou seja, 10 vezes por segundo) o controlador lê três grandezas:

| Sensor | Como é obtido | Unidade | Referência |
| --- | --- | --- | --- |
| **Desvio lateral** – distância do carro até o centro da faixa | posição do carro convertida para as coordenadas da faixa atual | m | 0 m (centro da faixa) |
| **Erro de ângulo** – diferença entre a direção da faixa (1 m à frente) e a direção do carro | ângulo da faixa menos ângulo do carro, ajustado para o intervalo de −180° a +180° | rad | 0 rad (carro alinhado) |
| **Velocidade** | velocidade do carro no simulador | km/h | velocidade desejada (40 km/h no teste inicial) |

O erro de ângulo é medido 1 m à frente do carro para antecipar o início das curvas, como um motorista que olha adiante.

### Atuadores

| Atuador | Faixa de valores | Significado |
| --- | --- | --- |
| **Direção (volante)** | −1 a +1 | −1 = toda para a direita, +1 = toda para a esquerda |
| **Acelerador / freio** | −1 a +1 | valores positivos aceleram, valores negativos freiam |

Os dois atuadores têm limite físico. Quando o PID pede mais que ±1, o comando é cortado (**saturação**), e isso precisa ser levado em conta na sintonia.

### Condições de falha

O simulador encerra a pista quando o carro **sai da pista**, **bate** ou **chega ao destino**. Isso define o critério de segurança do projeto: o controlador só é bem-sucedido se o carro chegar ao fim sem sair da pista.

## 3. Como pretendem modelar, controlar e comparar os resultados?

### 3.1 Modelagem

**Dinâmica lateral.** Para entender o problema usamos o modelo cinemático de bicicleta, linearizado para ângulos pequenos:

```
d(desvio_lateral)/dt = v · erro_de_angulo
d(erro_de_angulo)/dt = (v / L) · δ  −  v · κ
```

onde v é a velocidade, L a distância entre eixos, δ o ângulo das rodas (proporcional ao comando de direção) e κ a curvatura da pista. Duas conclusões saem desse modelo:

- O desvio lateral é a integral do erro de ângulo. Por isso controlar só o desvio lateral faz o carro oscilar, e controlar só o ângulo deixa o carro paralelo à faixa, mas deslocado do centro. Usar as duas medidas juntas resolve.
- O termo **−v·κ** funciona como uma perturbação: numa curva longa o carro precisa manter o volante virado o tempo todo. É isso que justifica testar o termo integral na direção.

Os ganhos também dependem da velocidade (v aparece multiplicando tudo), então um ajuste feito a 40 km/h pode não servir a 80 km/h. Isso será testado.

**Dinâmica longitudinal.** A velocidade segue aproximadamente um sistema de primeira ordem:

```
m · dv/dt = F_motor − F_arrasto − F_atrito
```

Como o arrasto e o atrito existem sempre, o carro precisa de um pouco de acelerador só para manter a velocidade. Um controlador só proporcional deixa um **erro em regime permanente** (o carro estabiliza abaixo da velocidade desejada); o termo integral elimina esse erro.

### 3.2 Estratégia de controle: PID

O grupo vai usar **três controladores PID**, cada um no formato:

```
comando = Kp·erro + Ki·(soma do erro no tempo) + Kd·(variação do erro)
```

em tempo discreto, com passo de 0,1 s:

- **PID de ângulo** + **PID de desvio lateral** → somados, geram o comando de **direção**;
- **PID de velocidade** → gera o comando de **acelerador/freio** a partir do erro entre a velocidade desejada e a atual.

A integral tem limite (**anti-windup**), para não acumular demais quando o atuador está saturado.

A sintonia parte dos ganhos usados pelo controlador interno do próprio MetaDrive e é ajustada por tentativa e erro, observando os gráficos de resposta. Ganhos iniciais:

| Malha | Kp | Ki | Kd |
| --- | --- | --- | --- |
| Ângulo | 1,7 | 0,1 | 0,35 |
| Desvio lateral | 0,3 | 0,02 | 0,005 |
| Velocidade | 0,08 | 0,03 | 0 |

O laço de controle, repetido a cada 0,1 s, é:

1. ler os sensores (desvio lateral, erro de ângulo, velocidade);
2. calcular os comandos com os PIDs;
3. limitar os comandos entre −1 e +1;
4. enviar os comandos ao carro e avançar a simulação.

Uma primeira versão desse controlador já foi implementada em Python e conduz o carro pelas pistas do MetaDrive.

### 3.3 Comparação dos resultados

**O que será comparado.** Para mostrar o efeito de cada termo, serão testadas três versões do controlador:

- **P** – só proporcional nas três malhas;
- **PD** – proporcional + derivativo;
- **PID** – completo.

**Métricas** (médias sobre as mesmas 10 pistas para todos os controladores):

| Métrica | O que mostra |
| --- | --- |
| Pistas completadas sem sair da faixa | segurança |
| Desvio lateral RMS (m) | precisão em manter o centro da faixa |
| Desvio lateral máximo (m) | o pior momento, ou seja, quão perto chegou de sair |
| Velocidade média e erro de velocidade em regime (km/h) | se atinge a velocidade desejada |
| Variação do comando de direção | suavidade e conforto (volante "nervoso" ou não) |

**Cenários de teste:**

1. pistas sem tráfego, a 40 km/h (cenário base);
2. velocidades mais altas (60 e 80 km/h), para ver até onde os ganhos funcionam;
3. pistas com outros veículos (tráfego leve);
4. largura de faixa variável, recurso do próprio MetaDrive.

**Apresentação.** Os resultados serão mostrados em tabelas com as métricas e em gráficos sobrepostos de desvio lateral, velocidade e comando de direção ao longo do tempo, para as três versões na mesma pista.

**Resultados esperados:** o P sozinho deve oscilar mais e deixar erro de velocidade; o D deve reduzir as oscilações nas saídas de curva; e o I deve zerar o erro de velocidade e reduzir o desvio em curvas longas.

## Como rodar

Requisitos: **Python 3.11** (versões 3.12+ ainda não têm o `pygame`/`panda3d` prontos para o MetaDrive no Windows).

```powershell
# 1. criar e ativar o ambiente virtual
py -3.11 -m venv metadrive-env
.\metadrive-env\Scripts\Activate.ps1

# 2. instalar as dependências
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3. rodar
python controle_carro_pid.py
```

No topo de `controle_carro_pid.py`, a variável `MODO` escolhe o que rodar:

- `MODO = "ver"` – abre a janela 3D e o PID dirige o carro pelas pistas;
- `MODO = "comparar"` – roda P, PD e PID nas mesmas pistas sem janela, imprime a tabela de métricas e salva o gráfico `comparacao_pid.png`.

## Estrutura do repositório

```
├── README.md               este relatório
├── controle_carro_pid.py   controlador PID e simulação
├── requirements.txt        dependências
└── .gitignore
```

## Referências

- MetaDrive – documentação oficial: metadrive-simulator.readthedocs.io
