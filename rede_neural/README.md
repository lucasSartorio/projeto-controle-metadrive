# Parte 2: rede neural que dirige o carro no MetaDrive

Uma rede neural (MLP 10 → 64 → 64 → 2) aprende a dirigir imitando o PID da Parte 1 (aprendizado por imitação). O código está dividido em 3 passos, executados em sequência.

| Arquivo | O que faz | Slide |
| --- | --- | --- |
| `comum.py` | PID da Parte 1, simulador e leitura das 10 entradas | 1 |
| `passo1_coletar_dados.py` | o PID dirige e grava os pares (X, Y) → `dados.npz` | 3 |
| `passo2_treinar_rede.py` | treina a rede → `rede_treinada.pt` e `curvas_de_perda.png` | 2, 3 e 4 |
| `passo3_testar_rede.py` | a rede dirige as pistas de teste e é comparada com o PID | 5 |

## Instalação

Usa o mesmo ambiente virtual da Parte 1 (`metadrive-env`, Python 3.11), com o PyTorch a mais:

```powershell
.\metadrive-env\Scripts\Activate.ps1
python -m pip install torch
cd rede_neural
```

## Passo 1: coletar os dados (~4 min)

```powershell
python passo1_coletar_dados.py
```

O PID dirige 300 pistas, cada uma com uma velocidade-alvo sorteada entre 30 e 80 km/h. A cada 0,1 s são gravadas as 10 entradas (X) e o comando do PID (Y).

Dois detalhes da coleta:

- **O ruído vai para o carro, não para o rótulo.** O carro recebe `comando + ruído` e sai um pouco do centro, mas o que é gravado é o comando limpo do PID. Assim a rede aprende a **corrigir** um desvio.
- **Quando o PID sai da pista, os últimos 3 s são descartados**, para não ensinar comandos errados.

Observação: o PID da Parte 1 sai da pista em 246 das 300 pistas, sempre em cruzamentos. O sensor de desvio usa a faixa "atual", que muda de repente na junção (o desvio salta de −1,6 m para +1,7 m em um passo). Como a rede imita o PID, ela herda esse defeito.

## Passo 2: treinar (~1 min)

```powershell
python passo2_treinar_rede.py
```

A cada batch de 256 amostras, o laço de treino faz:

1. `rede(X)`, o **forward**: a rede calcula um comando.
2. `perda_ponderada(...)`: mede o erro (MSE, com a direção valendo o dobro).
3. `zero_grad()`: zera os gradientes da rodada anterior.
4. `perda.backward()`, o **backpropagation**: calcula como cada um dos 4.994 parâmetros influenciou o erro.
5. `otimizador.step()`: o Adam ajusta os pesos na direção que diminui o erro.

Uma **época** é uma passada por todos os dados de treino.

Resultado (`curvas_de_perda.png`):

- As curvas de treino e validação caem juntas e se estabilizam: **não houve overfitting**.
- O early stopping parou na época 81; a melhor validação foi na época 66.
- A validação fica um pouco abaixo do treino porque as pistas de validação têm trechos um pouco mais fáceis e, no treino, o carro é tirado do centro de propósito pelo ruído.

## Passo 3: testar dirigindo (~1 min)

```powershell
python passo3_testar_rede.py
```

Para ver a rede dirigindo na janela 3D, troque `MODO = "ver"` no topo do arquivo.

Resultado nas pistas de teste (255 a 299, nunca vistas pela rede), a 40 km/h:

| Controlador | Chegou | Desvio RMS | Desvio máx | Erro vel. | Variação direção |
| --- | --- | --- | --- | --- | --- |
| PID | 17/45 | 0,234 m | 1,27 m | +0,3 km/h | 0,021 |
| Rede | 13/45 | 0,368 m | 1,96 m | −4,8 km/h | 0,026 |

- **A imitação funcionou:** em `comparacao_rede_pid.png`, desvio, velocidade e direção da rede quase se sobrepõem aos do PID, e os dois saem da pista no mesmo cruzamento.
- **A rede é um pouco pior que o PID:** concluiu 76% das pistas que o PID concluiu (a meta proposta era 90%). É a limitação esperada de um método que imita um professor.
- **Erro de velocidade de −4,8 km/h:** a rede anda acima de 40 km/h. O PID corrige essa sobra com o termo integral; a rede não tem integrador.

## Glossário

- **Aprendizado por imitação (behavioral cloning):** aprender copiando as decisões de um especialista, aqui o PID.
- **Época:** uma passada por todos os dados de treino.
- **Batch:** quantas amostras a rede vê antes de cada ajuste de pesos.
- **Malha fechada:** a saída da rede muda o carro, que muda a próxima entrada. É onde os erros se acumulam, por isso é o teste que vale.
