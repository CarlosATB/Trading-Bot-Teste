# Empresa de Trading: laboratório de trading quantitativo com Machine Learning

**Projeto concluído (novembro de 2026)** · Python · BTC/USDT · dados reais da Binance · sem dinheiro real

Um laboratório que testa, com rigor de pesquisa quantitativa, se bots de trading conseguem ganhar do simples "comprar e segurar" Bitcoin. Ele é organizado como uma empresa: cada estratégia é um **estagiário**, um **RH** automático avalia o desempenho e redistribui o capital, e o **buy and hold** é a régua que todos precisam superar.

Ao longo de 5 versões e uma prova final em dados nunca vistos, o projeto testou regras fixas, XGBoost, LightGBM com meta-labeling, regressão logística, comitês com detector de regime e uma estratégia de "comprar o pânico". **Nenhum bot venceu o mercado de forma confiável.** O único que protegeu capital na prova final foi o mais simples: em 2026, ano em que o BTC caiu 42%, a Régua (regressão logística) perdeu 20%.

O valor do projeto está no método. Os testes não olham o futuro, os custos são reais, o overfitting é medido e há uma prova final guardada até o fim, que impediu um resultado de sorte de virar decisão de investimento.

![Prova final em 2026](docs/prova_2026_patrimonio.png)

---

## Sumário

1. [Destaques](#destaques)
2. [A ideia: uma empresa de bots](#a-ideia-uma-empresa-de-bots)
3. [Como funciona](#como-funciona)
4. [Metodologia](#metodologia)
5. [A equipe de bots](#a-equipe-de-bots)
6. [Linha do tempo das versões](#linha-do-tempo-das-versões)
7. [Resultado final](#resultado-final-prova-2026)
8. [O que aprendemos](#o-que-aprendemos)
9. [Onde paramos e próximos passos](#onde-paramos-e-próximos-passos)
10. [Ferramentas](#ferramentas)
11. [Estrutura do repositório e como reproduzir](#estrutura-do-repositório)

---

## Destaques

- **Pipeline completo de pesquisa quantitativa:**
  - coleta de dados da Binance (spot, futuros perpétuos, funding e open interest, desde 2017);
  - cerca de 75 features estacionárias;
  - rótulos *triple-barrier*;
  - treino *walk-forward* semanal;
  - simulador com alvo, stop, short e funding;
  - métricas de risco.
- **Validação sem vazamento de informação:**
  - *purging* dos rótulos que invadem o período testado;
  - Optuna aninhado (cada ano usa parâmetros escolhidos só com anos anteriores);
  - 6 testes automáticos que provam que nenhuma decisão usa dados do futuro.
- **Controle de overfitting:**
  - **Deflated Sharpe Ratio**, que desconta as 558 tentativas feitas no projeto;
  - "chance de ser sorte" binomial;
  - robustez sem as melhores operações;
  - disciplina de amostras com uma **prova final intocada**.
- **Explicabilidade:** SHAP para entender o LightGBM e coeficientes padronizados para a regressão logística, além de análise das operações por regime de mercado.
- **Rastreamento de experimentos** com MLflow e um relatório versionado por rodada: [v0.1](RESULTADOS.md) → [v0.2](RESULTADOS_v0.2.md) → [v0.3](RESULTADOS_v0.3.md) → [v0.4](RESULTADOS_v0.4.md) → [v0.5](RESULTADOS_v0.5.md) → [prova 2026](RESULTADOS_prova_2026.md).
- **Resultado honesto:** o projeto documenta um resultado negativo e mostra como ele foi descoberto, incluindo um caso real de overfitting por pesquisa.

---

## A ideia: uma empresa de bots

| Papel | O que é |
|---|---|
| **Dono** | Define as regras e decide o que fazer com os resultados. |
| **Estagiários** | As estratégias. Cada uma tem nome e opera com uma carteira virtual. |
| **RH (gerente)** | Avalia os estagiários a cada 4 semanas e redistribui o capital: promove (dobro de capital), adverte (metade) ou demite (zero). |
| **Benchmark** | O buy and hold de BTC. Não é estagiário: é a régua. |

**Plano de carreira (RH):**

| Situação | Consequência |
|---|---|
| Primeiras 26 semanas | Experiência: todos recebem o mesmo capital |
| Ganhou do Benchmark por mais de 5 p.p. nas últimas 26 semanas | Promovido: dobro de capital |
| Perdeu do Benchmark nas últimas 26 semanas | Advertido: metade do capital |
| 3 advertências seguidas | Demitido |
| Queda máxima acima de 50% | Demitido na hora |

**Uma regra para todos.** Nenhum estagiário opera só porque viu uma tendência. Antes de cada entrada, todos precisam considerar a probabilidade de bater a barreira de lucro, a de bater a de prejuízo, o tempo esperado até uma delas, as taxas, o spread e o slippage, e a relação entre retorno esperado e risco. Os modelos só estimam probabilidades. A decisão de comprar, vender ou ficar fora, e o tamanho da posição, saem sempre da mesma regra (`ml/regra.py`).

---

## Como funciona

```mermaid
flowchart LR
    A[Binance<br/>spot, perpétuo,<br/>funding, open interest] --> B[Features<br/>~75 estacionárias]
    A --> C[Rótulos<br/>triple-barrier 24h]
    B --> D[Walk-forward semanal<br/>purging + pesos]
    C --> D
    D --> E[Estagiário<br/>probabilidades de<br/>alta / tempo / baixa]
    E --> F[Regra para todos<br/>valor esperado, risco,<br/>tempo, custos, Kelly]
    F --> G[Simulador<br/>alvo, stop, short,<br/>funding, custos]
    G --> H[Avaliação<br/>RH, regimes, Sharpe,<br/>DSR, capture]
```

**Cada semana é um teste separado** (de segunda 00:00 a domingo 23:59, UTC). Todo bot começa a semana em dólar e termina em dólar, em candles de 1 hora (168 por semana). A decisão é tomada no fechamento de um candle e vale a partir do candle seguinte.

---

## Metodologia

### Dados

| Fonte (API pública da Binance) | Uso |
|---|---|
| BTC/USDT spot, 1h, desde ago/2017 (73 mil candles até 2025, mais 2026) | preço, volume, fluxo agressor, número de negócios |
| ETH/USDT spot, 1h | ativo cruzado |
| BTCUSDT perpétuo, 1h, desde set/2019 | basis spot-perpétuo e fluxo nos futuros |
| Funding rate, desde set/2019 | custo do short e sentimento |
| Open interest e razões long/short (data.binance.vision), desde set/2020 | posicionamento dos traders |

### Features

Cerca de 75 features, todas estacionárias, para não depender do nível de preço:
- retornos em 8 escalas;
- volatilidade realizada e de Parkinson;
- distância de médias móveis;
- RSI e Bollinger;
- tendência (eficiência de Kaufman, inclinação, retorno de 6 semanas);
- microestrutura (fluxo agressor, tamanho médio dos negócios);
- derivativos (basis, funding, open interest, long/short);
- calendário;
- 11 features específicas de short.

### Rótulos *triple-barrier* (López de Prado, 2018)

Para cada hora, o alvo de aprendizado é qual destas três coisas acontece primeiro nas próximas 24h:
- o preço bate a **barreira de lucro**;
- o preço bate a **barreira de prejuízo**;
- passa o **tempo** sem bater nenhuma.

As barreiras são ajustadas à volatilidade do momento: 1 desvio padrão esperado em 24h.

### Simulador realista

- Custo de 0,15% por lado (taxa de 0,1% e slippage de 0,05%), proporcional ao tamanho da posição.
- Compras no spot. Vendas (short) no perpétuo, pagando ou recebendo funding a cada 8h.
- Alvo e stop no mesmo candle contam como stop (hipótese pessimista). Gaps saem no preço de abertura.
- Tamanho da posição por **meio Kelly**, limitado por volatility targeting.

### Aprender sem olhar o futuro

- **Walk-forward semanal:** toda semana cada modelo é retreinado só com o passado.
- **Purging:** rótulos de treino que terminariam dentro da semana operada são descartados.
- **Pesos:**
  - unicidade de rótulos sobrepostos (López de Prado);
  - recência, com meia-vida de 1 ano;
  - equilíbrio entre regimes de mercado;
  - reforço nos erros que o modelo cometeu ao vivo.
- **Optuna aninhado:** os hiperparâmetros de cada ano são escolhidos com os 1 ou 2 anos anteriores, simulando operações com custos.
- **6 testes automáticos** (`teste_sem_futuro.py`): bagunçam os preços depois de um instante e verificam que nenhuma decisão, feature, sinal ou probabilidade até aquele instante muda.

### Disciplina de amostras

| Amostra | Semanas | Uso |
|---|:-:|---|
| Treino 2021-2023 | 156 | aprendizado, com o RH avaliando |
| Prova sorteada 2024-2025 | 20 | v0.1 e v0.2 (depois aposentada por já ter sido vista) |
| **Amostra B** 2024-2025 | 84 | as semanas não sorteadas, usadas na v0.3 a v0.5 |
| **Prova final 2026** | 46 | guardada até o fim e rodada **uma única vez** |

Cada vez que uma prova rodou, ela ficou registrada (`relatorios/registro_da_prova.csv`), e todas as tentativas entram no Deflated Sharpe.

### Métricas

- Retorno, Sharpe e queda máxima.
- Diferença média por semana contra o BTC e % de semanas ganhando.
- **Capture Ratio** (quanto da alta o bot captura) e **Downside Capture** (quanto da queda ele evita).
- Desempenho por **regime de mercado** (alta forte, alta moderada, lateral, queda moderada, queda forte).
- **Deflated Sharpe Ratio** (Bailey e López de Prado).
- Chance binomial de "ser sorte".
- Resultado sem as 1, 5 e 10 melhores operações.

---

## A equipe de bots

| Bot | Modelo | Situação final |
|---|---|---|
| Veteranos (Médias 20/50 e 50/200, Reversão, Breakout, RSI) | Regras fixas | Demitidos em 2021. Em candles de 15min, os custos engoliram tudo. |
| **Xavier** | XGBoost (GPU) | Pausado: negativo em quase todas as janelas, com overfitting ao otimizar o Sharpe. |
| **Luna** | LightGBM + meta-labeling | Variante final (sem calendário, com bloqueio de shorts) **reprovada** na prova 2026. |
| **Régua** | Regressão logística (base de comparação) | **O mais robusto.** Reprovada em 2026, mas perdeu menos da metade do BTC. |
| Régua 2 | Logística elastic-net + features de short | Arquivada: pior que a original em todas as janelas. |
| Pânico | Regra explícita (fundo da faixa + funding negativo + volatilidade alta) | Não operou: a regra para todos vetou um sinal sem vantagem. |
| Comitês | Detector de regime (LightGBM e regra simples) + Luna/Régua/HOLD | Pausados: não superaram a Régua sozinha. |
| Lucas e Tereza | LSTM e Transformer | Demitidos antes de começar (decisão do dono). |

---

## Linha do tempo das versões

| Versão | Pergunta | O que mudou | Resultado principal |
|---|---|---|---|
| **Fase 0** | Regras clássicas funcionam? | Dados reais, teste semanal, custos, RH | Todas demitidas em 2021. Em 15min foi pior: 18 a 26 trocas por semana. |
| **[v0.1](RESULTADOS.md)** | Machine Learning ajuda? | Triple-barrier, regra para todos, Xavier, Luna e Régua, Optuna, MLflow | Melhores que as regras fixas, mas ninguém aprovado. O Xavier ganhou em 14 de 20 semanas, ainda abaixo do BTC na média. |
| **[v0.2](RESULTADOS_v0.2.md)** | Eles só ficam parados? | Avaliação por regime, Capture Ratio, Optuna aninhado, dados desde 2017 | Confirmado: Capture perto de 0% na v0.1. A Luna chegou a +0,05% por semana sobre o BTC na prova sorteada. |
| **[v0.3](RESULTADOS_v0.3.md)** | Repete em outra amostra? | Amostra B (84 semanas novas), SHAP, comitê, Régua 2 | A Luna **não repetiu** (-0,84% por semana). O detector de regime acertava quase como um sorteio. |
| **[v0.4](RESULTADOS_v0.4.md)** | Por que cada um ganha ou perde? | Experimentos controlados, uma mudança por vez | A Régua ganha **comprando o pânico**. A Luna sem calendário ficou mais estável. |
| **[v0.5](RESULTADOS_v0.5.md)** | Dá para melhorar sem decorar? | Regra explícita de pânico, bloqueio de shorts contra a tendência | Luna + bloqueio: Sharpe **+1,07** na amostra B, contra +0,76 do BTC. A regra de pânico foi vetada. |
| **[Prova 2026](RESULTADOS_prova_2026.md)** | Confirma em dados nunca vistos? | Rodada única com 2 candidatos | **Ambos reprovados.** A Luna perdeu 37%, e a Régua perdeu 20%, contra 42% do BTC. |

---

## Resultado final (prova 2026)

46 semanas de 2026, nunca vistas por nenhum bot, parâmetro ou regra. O BTC caiu de cerca de US$ 92 mil para US$ 61 mil.

| | Retorno | Sharpe anual | Queda máxima | Semanas ganhando do BTC |
|---|:-:|:-:|:-:|:-:|
| **Régua** (regressão logística) | **-19,6%** | **-0,96** | **-28,8%** | 23 de 46 |
| Luna sem calendário + bloqueio de shorts | -37,3% | -2,88 | -40,4% | 24 de 46 |
| *BTC (buy and hold)* | *-41,7%* | *-1,11* | *-42,7%* | – |

![Sharpe por janela](docs/sharpe_por_janela.png)

O gráfico resume a principal lição do projeto. A Luna parecia excelente na amostra B (Sharpe +0,96 e +1,17), mas essa amostra já tinha sido usada para tomar decisões em três versões. Em dados realmente novos, o resultado desabou (Sharpe -2,88).

---

## O que aprendemos

1. **Overfitting por pesquisa é real e silencioso.** Nenhum modelo "olhou o futuro" diretamente: os testes automáticos garantem isso. Mesmo assim, de tanto decidir olhando para a mesma amostra (a amostra B), as escolhas foram se ajustando a ela. Só uma prova guardada até o fim revelou o problema.
2. **O mais simples foi o mais robusto.** A regressão logística, que entrou só como régua de comparação, foi o bot mais estável a partir da v0.3 (Sharpe positivo em 4 de 5 janelas) e o único que se defendeu em 2026. Modelos mais complexos (XGBoost, LightGBM, comitês) não trouxeram vantagem fora da amostra.
3. **Explicar o modelo muda a pesquisa.** O SHAP mostrou que a feature mais forte da Luna era o dia da semana, um padrão provavelmente decorado. A análise das operações mostrou que a Régua não era "especialista em short", como parecia, e sim uma **compradora de pânico**.
4. **Custos decidem.** Em candles de 15 minutos, as estratégias trocavam de posição até 26 vezes por semana e os custos engoliam qualquer vantagem.
5. **Uma regra de decisão comum protege contra ilusões.** A regra para todos vetou a estratégia de pânico, porque historicamente o sinal batia o stop tanto quanto o alvo, e impediu operações sem valor esperado positivo.
6. **Resultado negativo também é resultado.** Depois de 558 tentativas, o Deflated Sharpe nunca passou de 4%. Prever a direção do BTC hora a hora, depois dos custos, continua sem vantagem demonstrada, e saber disso evita perder dinheiro real.
7. **Proteção de capital é um objetivo diferente de "ganhar do mercado".** A Régua não ganhou do BTC na média, mas cortou a queda de 2026 pela metade, o que pode ter valor por si só.

---

## Onde paramos e próximos passos

O projeto foi encerrado depois da prova 2026. **Nenhum bot foi aprovado para paper trading ou dinheiro real.**

Se for retomado:

1. **Validar só no futuro.** Não restam dados históricos intocados. Qualquer versão nova precisa rodar em **paper trading ao vivo** (testnet da Binance) por 2 a 3 meses antes de qualquer conclusão.
2. **Mudar o objetivo da Régua para "proteger capital"**, com uma nova régua de aprovação: Sharpe e queda máxima melhores que os do BTC, em vez de retorno maior que o dele.
3. **Menos tentativas, com hipóteses econômicas claras.** Cada experimento consome evidência estatística.
4. **Fontes de informação diferentes** (liquidações, livro de ofertas gravado ao vivo) em vez de modelos mais complexos sobre os mesmos dados.

---

## Ferramentas

| Área | Ferramentas |
|---|---|
| Linguagem e dados | Python 3.12, pandas, NumPy, SciPy, requests |
| Machine Learning | XGBoost (GPU, CUDA), LightGBM, scikit-learn (regressão logística, elastic-net) |
| Otimização | Optuna (TPE), com validação walk-forward aninhada |
| Explicabilidade | SHAP (via LightGBM `pred_contrib`), coeficientes padronizados |
| Experimentos | MLflow (SQLite), relatórios versionados por tag no Git |
| Visualização | matplotlib |
| Dados | API pública da Binance (spot e futuros USDT-M) e data.binance.vision |
| Engenharia | Git e GitHub (branches, PRs, tags por versão), testes automáticos de vazamento temporal |
| Hardware | RTX 4060, 32 GB de RAM, i7-9700KF |

**Referências de método:** Marcos López de Prado, *Advances in Financial Machine Learning* (2018), para triple-barrier, meta-labeling, unicidade de rótulos e purging. Bailey e López de Prado (2014), para o Deflated Sharpe Ratio.

---

## Estrutura do repositório

```
├── dados.py                 # coleta da Binance (spot, perpétuo, funding, open interest) com cache
├── empresa.py               # teste semanal, custos, RH e métricas
├── estagiarios.py           # veteranos de regras fixas
├── main.py                  # fase 0: veteranos em 1h e 15min
├── main_ml.py               # v0.1 e v0.2: Xavier, Luna e Régua
├── main_v03.py ... main_v05.py   # v0.3 a v0.5 e a prova 2026
├── otimizar.py, otimizar_v03.py  # Optuna aninhado
├── teste_sem_futuro.py      # 6 testes de que nada olha o futuro
├── ml/
│   ├── features.py          # ~75 features estacionárias
│   ├── rotulos.py           # triple-barrier
│   ├── regra.py             # uma regra para todos (valor esperado, risco, Kelly)
│   ├── simulador.py         # alvo, stop, short, funding, custos
│   ├── walkforward.py       # treino semanal, purging, pesos, reforço nos erros
│   ├── modelos.py           # Xavier, Luna (+ meta), Régua, Régua 2
│   ├── comite.py, v04.py    # detector de regime, comitês, variantes controladas
│   ├── panico.py            # regra explícita "compradora de pânico"
│   ├── regimes.py, analise.py, estatistica.py   # regimes, SHAP, robustez, DSR
│   └── amostras.py          # amostra B e prova 2026
├── relatorios/              # tabelas, saídas completas e registro das provas
├── docs/                    # gráficos deste README (gerados por docs/graficos.py)
└── RESULTADOS*.md           # relatório de cada versão
```

### Como reproduzir

```bash
pip install -r requirements.txt
python teste_sem_futuro.py                 # garante que nada olha o futuro
python main.py                             # fase 0: regras fixas (1h e 15min)
python main_ml.py                          # v0.1/v0.2: treino walk-forward
python main_v05.py                         # v0.5: treino + amostra B
```

Os dados são baixados automaticamente da API pública da Binance (não precisa de conta) e ficam em `cache/`. Uma rodada completa leva de 10 minutos a 1 hora, dependendo da versão.

---

## Autoria

Projeto concebido e conduzido por **Carlos ([@CarlosATB](https://github.com/CarlosATB))**: a ideia da empresa, as regras do RH e a regra para todos, a definição das frentes de cada versão e as decisões de manter, pausar ou demitir cada bot. A implementação foi feita com apoio de IA (Claude, da Anthropic).

> **Aviso:** projeto de estudo. Resultado passado não garante resultado futuro, e nada aqui é recomendação de investimento.
