# Quarto resultado (v0.4)

**Resumo:** a v0.4 fez experimentos controlados, uma mudança por vez e sempre comparada com a versão original. Três descobertas mudam o que sabíamos:

- **A Régua não é uma especialista em short.** As 10 melhores operações dela foram todas **compras** em semanas de queda forte. Ela compra a capitulação: o preço no fundo da faixa da semana, muito abaixo da média, funding negativo e volume alto.
- **A Luna sem calendário foi melhor nas semanas nunca vistas** (Sharpe +0,28 contra -0,41 na amostra B) e mais estável: Sharpe positivo em 3 de 5 janelas, contra 1 de 5 da original. No treino, porém, ela piorou. Isso reforça a suspeita de que o dia da semana era um padrão decorado.
- **Nenhum comitê superou a Régua sozinha** na amostra B.

O filtro de volatilidade ajudou no treino e piorou na amostra B. Tirar o calendário do Xavier não deu um resultado claro. Nenhum bot ganhou do BTC na média, e a prova 2026 continua guardada.

## O que o Carlos mudou

| Frente | Mudança | Como foi implementada |
|---|---|---|
| 1. Régua | Investigar as 10 melhores operações, filtro de volatilidade para laterais e teste sem as melhores operações | A Régua original não mudou. A variante "Régua + filtro" bloqueia novas entradas quando a volatilidade está abaixo de um percentil do último ano (só com o passado). O percentil (0, 20, 35 ou 50) é escolhido com os 2 anos anteriores, e o escolhido foi 35. |
| 2. Luna | Sem as features de calendário e investigação dos shorts | "Luna sem calendário": a mesma Luna (mesmos parâmetros, mesmo meta) só sem hora e dia da semana. Sem nenhum Optuna. |
| 3. Comitê | Detector simples e alternativa de confiança, comparados com a Régua sozinha | **Simples:** Régua quando a queda de 6 semanas passa de um limite (5, 10 ou 15%, escolhido com os 2 anos anteriores) e a volatilidade está acima da mediana do ano; Luna com tendência de 6 semanas positiva; HOLD no resto. **Confiança:** a Luna decide primeiro e, quando ela não quer operar, a Régua assume. |
| 4. Xavier | Experimento controlado | Os mesmos parâmetros do Sharpe + drawdown da v0.3, só sem calendário. Nenhuma tentativa nova de Optuna. |

## Amostra B: 84 semanas nunca vistas (2024 e 2025)

| Bot | Diferença média por semana | Sharpe anual | Queda máxima | Comparado com a original |
|---|:-:|:-:|:-:|---|
| Régua (original) | -0,48% | **+0,31** | **-18,5%** | – |
| Régua + filtro de volatilidade | -0,65% | -0,06 | -21,2% | pior |
| Luna (original) | -0,84% | -0,41 | -31,7% | – |
| **Luna sem calendário** | **-0,47%** | **+0,28** | -21,1% | **melhor** |
| Comitê simples (6 semanas + vol) | -0,69% | -0,12 | -25,6% | pior que a Régua |
| Comitê confiança (Luna, senão Régua) | -0,66% | -0,04 | -27,2% | pior que a Régua |
| Comitê v0.3 (referência) | -0,47% | +0,31 | -23,5% | igual à Régua |
| Xavier [Sharpe + drawdown] | -0,86% | -0,46 | -22,0% | – |
| Xavier sem calendário | -1,00% | -0,72 | -37,6% | pior |
| *BTC* | – | *+0,76* | *-37,5%* | |

## Treino: 2021 a 2023 (156 semanas)

| Bot | Diferença média por semana | Sharpe anual | Queda máxima | Comparado com a original |
|---|:-:|:-:|:-:|---|
| Régua (original) | +0,11% | +0,57 | -62,2% | – |
| **Régua + filtro de volatilidade** | +0,12% | **+0,77** | **-40,3%** | **melhor** |
| Luna (original) | -0,06% | +0,37 | -37,9% | – |
| Luna sem calendário | -0,39% | -0,36 | -38,2% | pior |
| Comitê confiança | **+0,18%** | +0,62 | -63,9% | melhor que a Régua |
| Comitê simples | +0,01% | +0,61 | **-29,7%** | pior que a Régua no excesso |
| Xavier [Sharpe + drawdown] | -0,63% | -0,89 | -57,6% | – |
| Xavier sem calendário | -0,35% | -0,24 | -36,3% | melhor |
| *BTC* | – | *+0,20* | *-78,9%* | |

### Sharpe anual por janela (quantas foram positivas)

| Bot | 2021 | 2022 | 2023 | 2024 (B) | 2025 (B) | Positivas |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| **Régua (original)** | +1,28 | +1,03 | -1,35 | +0,49 | +0,13 | **4 de 5** |
| Régua + filtro | +1,19 | +1,58 | -0,97 | +0,29 | -0,54 | 3 de 5 |
| Luna (original) | +1,53 | -0,13 | -0,51 | -0,60 | -0,15 | 1 de 5 |
| **Luna sem calendário** | -0,33 | +0,74 | -1,14 | +0,09 | +0,58 | **3 de 5** |
| Comitê simples | +0,94 | +1,60 | -0,50 | -0,13 | -0,10 | 2 de 5 |
| Comitê confiança | +1,52 | +0,87 | -1,04 | -0,34 | +0,34 | 3 de 5 |
| Xavier [Sharpe + drawdown] | -1,08 | -0,77 | -0,92 | -1,11 | +0,33 | 1 de 5 |
| Xavier sem calendário | -0,25 | +0,47 | -1,55 | -1,94 | +0,84 | 2 de 5 |

## Frente 1: Régua original

**As 10 melhores operações foram todas compras.** Em 9 das 10, a semana foi de queda forte (crash de mar/2020, quedas de jan/2021, mai e jun/2022 com Luna/Terra e 3AC, nov/2022 com a FTX). Três delas são de 2020, o estágio. Comparando o contexto na entrada com a média de todas as operações:

| Na entrada | 10 melhores | Todas as operações |
|---|:-:|:-:|
| Posição na faixa da semana (0 = no fundo) | 0,16 | 0,55 |
| Distância da média de 168h (em desvios) | -1,26 | +0,06 |
| Funding (z-score) | **-1,98** | +0,13 |
| Negócios (z-score) | 1,72 | 1,38 |
| Volatilidade anual | **141%** | 60% |

Ou seja, a Régua ganha dinheiro comprando o pânico: preço no fundo, muita gente vendida pagando funding negativo e volume e volatilidade explodindo.

**Filtro de volatilidade:** no treino, ele cortou as perdas nas semanas laterais de -1,06% para -0,35% por semana e subiu o Sharpe de +0,57 para +0,77. Na amostra B, porém, piorou o Sharpe de +0,31 para -0,06. Ele não generalizou.

**Robustez sem as melhores operações** (soma dos retornos das operações):

| Amostra | Régua: todas | sem as 5 melhores | sem as 10 melhores | Filtro: todas | sem as 10 melhores |
|---|:-:|:-:|:-:|:-:|:-:|
| Treino | +57,0% | +41,4% | +26,2% | +58,9% | +28,1% |
| Amostra B | +14,0% | **-0,8%** | **-15,1%** | +0,0% | -29,1% |

No treino, a Régua segue positiva mesmo sem as 10 melhores. Na amostra B, depende das 5 melhores.

## Frente 2: Luna

**Sem calendário** ela foi melhor na amostra B e nas janelas: 3 de 5 positivas, contra 1 de 5 da original. A maior mudança foi nas semanas de queda forte da amostra B, que passaram de -1,37% para +1,58% por semana. No treino, ela piorou (Sharpe de +0,37 para -0,36). Isso é coerente com a hipótese de que o calendário ajudava a "decorar" o treino.

**As vendas (short) da Luna original:**

| | Treino 2021-2023 | Amostra B |
|---|:-:|:-:|
| Vendas: soma / acerto | **+33,6%** / 54% | **-15,9%** / 50% |
| Compras: soma / acerto | -4,4% / 50% | -0,9% / 52% |
| Vendas em semanas de alta (forte + moderada) | -39,7% | **-46,5%** |
| Vendas em semanas de queda (forte + moderada) | +68,3% | +28,5% |
| Vendas **contra** a tendência de 6 semanas | +12,9% | **-17,5%** |
| Vendas a favor da tendência de 6 semanas | +20,7% | +1,6% |

As vendas funcionam nas quedas e dão prejuízo quando ela vende contra uma tendência de alta, e na amostra B isso pesou mais.

## Frente 3: Comitê

| Amostra B | Sharpe | Diferença média | Superou a Régua sozinha? | Quem comandou |
|---|:-:|:-:|:-:|---|
| Comitê simples | -0,12 | -0,69% | não | Luna 60%, HOLD 32%, Régua 8% |
| Comitê confiança | -0,04 | -0,66% | não | Régua 88%, Luna 12% |
| Régua sozinha | **+0,31** | **-0,48%** | – | |

No treino, o comitê de confiança superou a Régua (Sharpe +0,62 contra +0,57 e excesso +0,18% contra +0,11%), mas não repetiu na amostra B. O detector simples também não prevê bem: quando ele passou o comando para a Régua, a semana foi de queda forte só 30% das vezes.

## Frente 4: Xavier

| | Treino: Sharpe | Amostra B: Sharpe |
|---|:-:|:-:|
| Xavier [Sharpe + drawdown] | -0,89 | **-0,46** |
| Sem calendário | **-0,24** | -0,72 |

Tirar o calendário melhorou o treino e piorou a amostra B. Como foi uma mudança só, o resultado é confiável, mas inconclusivo: o calendário não é o problema principal do Xavier.

## O que aprendemos

1. **A vantagem da Régua é comprar o pânico**, não vender. É uma estratégia de reversão em quedas fortes, e por isso depende de poucos momentos extremos.
2. **O calendário atrapalhava a Luna** fora do treino. Sem ele, ela ficou mais estável.
3. **As vendas da Luna contra a tendência de alta dão prejuízo** nas semanas nunca vistas.
4. **O comitê ainda não se pagou:** nenhuma versão ganhou da Régua sozinha na amostra B.
5. **Filtros ajustados no passado não garantem nada:** o filtro de volatilidade foi bem no treino e mal na amostra B.
6. **Alerta de rigor:** a amostra B já foi usada para tomar decisões na v0.3 e na v0.4. Ela começa a ficar "gasta". Qualquer mudança escolhida olhando para ela precisa ser confirmada na prova 2026.
7. **Ainda não há evidência de habilidade.** O maior Deflated Sharpe foi 4%, já descontando 547 tentativas.

## Sugestões para a v0.5

1. **Régua "compradora de pânico":** transformar a descoberta numa regra explícita e simples (compra só com preço no fundo da faixa, funding negativo e volatilidade alta) e comparar com a Régua original. Como é uma hipótese econômica clara, e não um ajuste fino, o risco de overfitting é menor.
2. **Luna sem calendário como nova referência**, e um teste controlado: proibir vendas contra a tendência de 6 semanas.
3. **Pausar o comitê** até algum bot ganhar da Régua sozinho em semanas nunca vistas.
4. **Pausar o Xavier**, que ficou negativo em quase todas as janelas, e concentrar o esforço na Régua e na Luna.
5. **Prova 2026:** usar no fim da v0.5 só com os 1 ou 2 melhores candidatos, uma única vez, para confirmar o que a amostra B sugeriu.

Detalhes completos: [`relatorios/saida_v0.4.txt`](relatorios/saida_v0.4.txt). Versões anteriores: [v0.3](RESULTADOS_v0.3.md), [v0.2](RESULTADOS_v0.2.md) e [v0.1](RESULTADOS.md).

> Resultado passado não garante resultado futuro. Projeto de estudo, sem dinheiro real.
