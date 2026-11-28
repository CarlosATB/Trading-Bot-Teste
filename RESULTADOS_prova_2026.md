# Prova 2026 (rodada única)

**Resumo:** os dois candidatos foram **reprovados**.

- **Luna sem calendário + bloqueio de shorts:** não confirmou a amostra B. Em 2026 ela perdeu 37,3%, com Sharpe -2,88 e queda máxima de 40,4%. É praticamente o mesmo tombo do BTC, sem nenhuma proteção.
- **Régua original:** perdeu menos que o BTC (-19,6% contra -41,7%), com queda máxima menor (28,8% contra 42,7%), mas também perdeu dinheiro (Sharpe -0,96) e ganhou do BTC em só metade das semanas.

A prova confirmou o alerta da v0.4 e da v0.5: o bloqueio de shorts foi sugerido olhando para a amostra B, e o bom resultado da amostra B não se repetiu em semanas realmente novas.

## Como foi a prova

- **Semanas:** as 46 semanas inteiras de 2026, de 5 de janeiro a 22 de novembro. Nenhum bot, parâmetro ou regra tinha visto esses dados.
- **Candidatos escolhidos antes de rodar:** a Luna sem calendário + bloqueio de shorts e a Régua original, sem nenhum ajuste.
- **Execução:** a mesma da v0.5. Retreino semana a semana, só com o passado, com a regra para todos, custos de 0,15% por lado e funding.
- **Rodada única,** registrada em `relatorios/registro_da_prova.csv`.
- **Checagem de consistência:** o treino 2021-2023 e a amostra B deram exatamente os mesmos números da v0.5.

**O mercado em 2026:** o BTC caiu de cerca de US$ 92 mil para US$ 61 mil. O Buy and hold semanal perdeu 41,7% no período, com Sharpe -1,11 e queda máxima de 42,7%. Foram 23 semanas de queda (9 fortes), 15 de alta (5 fortes) e 8 laterais.

## Resultado

| Prova 2026 (46 semanas) | Semanas ganhando do BTC | Diferença média por semana | Retorno no período | Sharpe anual | Queda máxima | Downside Capture |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| **Régua (original)** | 23 de 46 (50%) | **+0,55%** | **-19,6%** | **-0,96** | **-28,8%** | **+9%** |
| **Luna sem calendário + bloqueio** | 24 de 46 (52%) | 0,00% | -37,3% | -2,88 | -40,4% | +33% |
| *BTC (buy and hold)* | – | – | *-41,7%* | *-1,11* | *-42,7%* | *100%* |

Pelo critério antigo de "ganhar do BTC na maioria das semanas", a Luna passaria raspando (24 de 46). Mas a chance de isso ser sorte é de cerca de 44%, e ela perdeu quase tanto quanto o BTC com um risco bem pior. Ela foi reprovada no que importa.

### Por regime (retorno médio por semana)

| Regime | Semanas | Luna + bloqueio | Régua | 
|---|:-:|:-:|:-:|
| Alta forte | 5 | **+0,77%** | -0,58% |
| Alta moderada | 10 | -0,58% | -0,54% |
| Lateral | 8 | -1,33% | -0,51% |
| Queda moderada | 14 | -0,89% | -0,87% |
| Queda forte | 9 | -2,21% | **+0,57%** |

### Operações

| | Operações | Compras / vendas | Acerto | Soma dos retornos | Ganho nos alvos | Perda nos stops |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Luna + bloqueio | 66 | 43 / 23 | **33%** | -45,1% | +37,0% | -68,0% |
| Régua | 84 | 52 / 32 | 45% | -20,1% | +60,9% | -54,1% |

Na Régua, mesmo tirando a melhor operação, a soma fica negativa (-23,1%). Em 2026 não houve uma vantagem escondida em poucas operações: ela simplesmente errou mais do que acertou.

## O que aprendemos

1. **A amostra B não era mais confiável.** Ela foi usada para decidir na v0.3, na v0.4 e na v0.5, e o melhor resultado dela (Sharpe +1,07) virou Sharpe -2,88 em semanas novas. É o "overfitting por pesquisa": de tanto olhar para os mesmos dados, a gente acaba ajustando para eles sem perceber.
2. **A Régua é o único bot que se defendeu em ano de queda.** Ela perdeu menos da metade do BTC e ganhou nas semanas de queda forte (+0,57% por semana), mas ainda perdeu dinheiro.
3. **Prever a direção do BTC hora a hora, depois dos custos, continua sem vantagem demonstrada.** Depois de 5 versões e 558 tentativas, nenhum bot mostrou habilidade de forma estatisticamente sólida.
4. **O processo funcionou.** Guardar uma prova intocada evitou que um resultado de sorte fosse para a testnet ou, pior, para o dinheiro real.

## Sugestões para a v0.6

1. **Não ir para o dinheiro real e não começar a testnet com a Luna.** Nenhum bot passou.
2. **Daqui para frente, a única prova limpa é o futuro.** Como não há mais dados históricos intocados, qualquer versão nova deve ser validada em paper trading ao vivo, na testnet, de 2 a 3 meses, antes de qualquer conclusão.
3. **Mudar o objetivo da Régua de "ganhar do BTC" para "proteger o capital".** Ela foi a única a reduzir a queda em 2026 (28,8% contra 42,7%). Um bot que fica com parte da alta e corta metade das quedas pode valer a pena, mesmo sem ganhar do BTC na média. Isso exige redefinir a régua de aprovação, por exemplo Sharpe e queda máxima melhores que os do BTC.
4. **Menos tentativas, mais tempo.** Cada versão nova consome evidência. Vale testar poucas ideias, com hipóteses econômicas claras, e esperar dados novos para julgar.

Detalhes completos: [`relatorios/saida_v0.5_prova2026.txt`](relatorios/saida_v0.5_prova2026.txt). Versões anteriores: [v0.5](RESULTADOS_v0.5.md), [v0.4](RESULTADOS_v0.4.md), [v0.3](RESULTADOS_v0.3.md), [v0.2](RESULTADOS_v0.2.md) e [v0.1](RESULTADOS.md).

> Resultado passado não garante resultado futuro. Projeto de estudo, sem dinheiro real.
