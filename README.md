# I Know Ball

Previsão do vencedor de jogos da NBA, com probabilidade, a partir de 12 temporadas de dados. O modelo acerta **68,5%** dos jogos da temporada 2025-26 (teste), contra 55,4% de "o mandante sempre vence", e as probabilidades são calibradas: quando ele diz 75%, o favorito vence perto de 75% das vezes.

Com essas probabilidades, uma **simulação de Monte Carlo** joga o resto da temporada e os playoffs 10 mil vezes para estimar a chance de título de cada time. Tudo pode ser perguntado em linguagem natural a um **bot no Telegram** ([Hermes Agent](https://github.com/NousResearch/hermes-agent)): "quem ganha hoje?" ou "quem é o favorito ao título?".

Projeto final da disciplina de Introdução à Ciência de Dados (ADS, IFSC São José, 2026.2).

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ifsc-sj-projetos-ia/2026-2-i-know-ball/blob/main/notebooks/iknowball.ipynb)

## Sumário

1. [Problema e motivação](#problema-e-motivação)
2. [Dados](#dados)
3. [Modelo e resultados](#modelo-e-resultados)
4. [Simulação do título](#simulação-do-título)
5. [Bot no Telegram](#bot-no-telegram)
6. [Como executar](#como-executar)
7. [Estrutura do repositório](#estrutura-do-repositório)
8. [Limitações e próximos passos](#limitações-e-próximos-passos)
9. [Licença](#licença)

Relatório curto (escopo, requisitos e análise ética): [RELATORIO.md](RELATORIO.md). Slides da apresentação: [docs/apresentacao.pdf](docs/apresentacao.pdf) (fonte em `docs/slides.html`).

## Problema e motivação

"Quem ganha hoje?" é a pergunta mais comum de quem acompanha a NBA, e quase sempre é respondida no achismo ou pela odd de uma casa de apostas, que embute a margem da casa e não explica o porquê.

O projeto responde com uma **probabilidade** calculada só com informação pública e disponível antes do jogo, e mede com honestidade o quanto ela acerta. Três decisões guiam o trabalho:

- **Alvo = vencedor de cada jogo**, não o campeão. Campeões são ~12 exemplos no período, pouco para aprender; jogos são mais de 14 mil.
- **Probabilidade, não só "quem ganha".** Uma previsão de 52% e uma de 85% são coisas diferentes, e a métrica principal (log loss) cobra isso.
- **Referências de comparação:** mandante sempre vence (~55%), Elo puro (~66-69%) e o teto realista das casas de apostas (~68-70%). Vencer as casas de forma consistente é improvável; chegar perto delas com um modelo aberto e explicável é a meta.

## Dados

| | |
|---|---|
| **Fonte** | `stats.nba.com`, pela biblioteca [nba_api](https://github.com/swar/nba_api) (endpoint `LeagueGameFinder`) |
| **Período** | temporadas 2014-15 a 2026-27 (em andamento) |
| **Snapshot** | `data/jogos.csv`, versionado no repositório: 1 linha por time por jogo, 31.470 linhas (temporada regular e playoffs) |
| **Após o tratamento** | 14.724 jogos de temporada regular, 1 linha por jogo |

O período começa em 2014-15, início da era do arremesso de 3 pontos. Jogos mais antigos são de um basquete diferente e atrapalhariam mais do que ajudariam (*concept drift*).

### Tratamento (`dados.montar_jogos`)

1. Mantém só a **temporada regular**. Playoffs têm outra dinâmica e poucos jogos.
2. Junta as 2 linhas de cada jogo numa só, **mandante x visitante** (o mandante é quem tem `vs.` no `MATCHUP`).
3. Descarta **jogos em quadra neutra** (México, Paris, finais da NBA Cup), que vêm com `@` nos dois lados: não têm mandante. São 11 desde 2024-25.
4. Descarta **jogos em andamento** (sem `WL`).
5. Cria o alvo `mandante_venceu` (0/1) e o `saldo` (pontos do mandante menos os do visitante).

### Principais variáveis usadas

| Variável | Origem |
|---|---|
| `pts`, `fga`, `fta`, `oreb`, `tov` | box score de cada lado (usados só nas janelas dos jogos **anteriores**) |
| `data`, `temporada`, `mandante`, `visitante` | identificação e ordem temporal |
| `mandante_venceu` | **alvo** |

### Achado da exploração: a vantagem de casa encolheu

![Vantagem de jogar em casa por temporada](docs/img/mando.png)

O mandante vencia 58-59% dos jogos até 2018-19 e vence 54-55% desde 2019-20. Por isso a divisão treino/teste é **temporal** e o bônus de casa do Elo foi recalibrado.

## Modelo e resultados

### Features (tudo calculado só com o que se sabia antes do jogo)

| Feature | O que é |
|---|---|
| `dif_elo` | diferença de **Elo** entre mandante e visitante |
| `dif_saldo10` | diferença do saldo médio nos últimos 10 jogos (forma) |
| `b2b_m`, `b2b_v` | mandante / visitante jogou ontem (back-to-back) |

O **Elo** dá uma nota a cada time e a atualiza a cada jogo: o vencedor ganha pontos e o perdedor perde, mais quando a vitória é inesperada ou por muitos pontos. Na virada de temporada, todos voltam 25% para a média. Isso evita o problema de amostra pequena: um time 3-0 no começo da temporada não vira "100%". **De onde vem a fórmula:** do método publicado pelo FiveThirtyEight em [How We Calculate NBA Elo Ratings](https://fivethirtyeight.com/features/how-we-calculate-nba-elo-ratings/) (2015). Só a **forma de calcular** veio de lá (K = 20, multiplicador de saldo, volta de 25% para a média). Os dados são os nossos (placares da `nba_api`) e o cálculo roda no nosso código (`features.calcular_elo`). Como já tínhamos os resultados de todos os jogos, faz mais sentido aproveitar um método conhecido e validado do que inventar uma fórmula. A única mudança foi o bônus de casa: de 100 para 50, escolhido na validação (`iknowball grade-elo`), porque o mando de quadra vale menos hoje. Nossa média é 1500 (a do original é 1505).

Outras 4 features foram testadas e saíram no *ablation* (`iknowball ablation`) por serem **redundantes**: ataque e defesa por 100 posses (o saldo já é ataque menos defesa) e dias de descanso (o back-to-back já captura o caso que importa). Os testes automáticos (`tests/`) garantem que nenhuma feature usa o próprio jogo.

### Divisão temporal

| Parte | Temporadas | Jogos | Uso |
|---|---|---|---|
| aquecimento | 2014-15 | 1.230 | só para o Elo começar com notas razoáveis |
| treino | 2015-16 a 2023-24 | 10.749 | ajustar os pesos |
| validação | 2024-25 | 1.225 | escolher features, modelo e hiperparâmetros |
| **teste** | **2025-26** | **1.225** | nota final, usado **uma única vez** |
| ao vivo | 2026-27 | em andamento | previsões registradas antes dos jogos |

Nada foi sorteado: na vida real o passado prevê o futuro, e misturar temporadas vazaria informação.

### Modelos comparados (validação 2024-25)

| Modelo | Acerto | Brier | Log loss |
|---|---|---|---|
| mandante sempre vence (baseline) | 54,4% | 0,249 | 0,690 |
| Elo puro (baseline) | 66,1% | 0,211 | 0,609 |
| **regressão logística, 4 features** | 67,0% | **0,209** | **0,604** |
| gradient boosting, melhor da grade | 67,4% | 0,210 | 0,607 |

- **Acerto**: fração de jogos em que o favorito do modelo venceu.
- **Brier**: erro quadrático médio da probabilidade (0,25 = chutar 50% em tudo; menor é melhor).
- **Log loss**: métrica principal. Pune caro a confiança errada, que é o que importa quando a probabilidade vai ser usada.

O gradient boosting (`HistGradientBoostingClassifier`, grade de taxa de aprendizado x profundidade, early stopping) acertou 0,4 ponto a mais, cerca de 5 jogos em 1.225, o que é ruído, e foi pior no log loss. A relação "diferença de Elo -> chance de vitória" é uma curva em S, exatamente o formato da logística, então não sobra padrão para as árvores encontrarem. **A logística foi escolhida**: é melhor no log loss, mais simples e explicável.

Pesos da logística (features padronizadas): `dif_elo` +0,74 domina; visitante em back-to-back +0,14; forma +0,05; o intercepto (+0,31) é a vantagem de casa.

### Nota final: teste 2025-26

Modelo treinado com 2015-16 a 2024-25 e medido uma vez em 2025-26, sem ajuste posterior (`iknowball teste`).

| Modelo | Acerto | Brier | Log loss |
|---|---|---|---|
| mandante sempre vence | 55,4% | 0,247 | 0,688 |
| Elo puro | 69,2% | 0,205 | 0,596 |
| **regressão logística (escolhida)** | **68,5%** | **0,205** | **0,596** |
| gradient boosting | 68,9% | 0,205 | 0,598 |

**Leitura crítica:** o modelo fica 13 pontos acima do baseline e perto do teto das casas de apostas. Mas o **Elo puro empatou** com a logística no teste: as features extras ajudaram na validação e não se confirmaram em dados novos. Quase toda a informação útil já está no Elo. O modelo não foi trocado depois disso, porque escolher pelo teste o transformaria numa segunda validação e a nota deixaria de ser honesta.

### Análise de erros

![Calibração no teste](docs/img/calibracao.png)

**Calibração:** os pontos ficam perto da diagonal. Quando o modelo diz 75%, o favorito vence perto de 75% das vezes. Os números ao lado de cada ponto são a quantidade de jogos na faixa.

![Acerto por mês no teste](docs/img/acerto_mes.png)

- **Meio da temporada é o mais difícil** (dezembro e janeiro, ~60%): lesões, trocas e rotação que o modelo não vê.
- **Fim da temporada é o mais fácil** (março e abril, 79-82%): times fora da briga pelos playoffs poupam jogadores, e o favorito fica claro.
- **Back-to-back** derruba o acerto de 69,6% para 66,0%: cansaço deixa o jogo mais imprevisível.

### Experimento: prever o saldo de pontos

Uma **regressão linear** com as mesmas 4 features prevê o saldo (pontos do mandante menos os do visitante). O saldo vira probabilidade supondo erro normal: P(vitória) = Φ(saldo / σ), com σ = 13,2 pontos (desvio do erro no treino). `iknowball saldo`, na validação 2024-25:

| | Resultado |
|---|---|
| erro médio do saldo, chutando a média | 12,6 pontos |
| erro médio do saldo, regressão | 10,9 pontos |
| log loss: logística / saldo -> Φ | 0,6041 / 0,6043 |

Os dois caminhos dão a mesma qualidade de probabilidade, então a logística continua como modelo principal e a regressão entra só para dizer **"por quantos pontos"** no `prever`. Pesos legíveis: jogar em casa vale +2,0 pontos entre times iguais, e jogar no dia seguinte custa ~2 pontos.

### Ao vivo: temporada 2026-27

`iknowball prever` grava as previsões em `data/previsoes.csv` **antes** dos jogos, e o horário do commit no GitHub serve de prova. `iknowball conferir` compara com o resultado real.

![Ao vivo por faixa de confiança](docs/img/ao_vivo.png)

Até 05/12/2026: **28 jogos conferidos, 15 acertos (53,6%)**, Brier 0,270 e log loss 0,741, contra 18,7 vitórias esperadas pelo próprio modelo (~1,5 desvio abaixo). A faixa de 70% ou mais é a que mais destoa: 6 de 11 contra 77% previstos, com zebras como DET 80% x ORL e SAS 81% em MIL.

Leitura: 28 jogos ainda é pouco (oscilação de ±13 pontos é normal), e novembro/dezembro é a fase mais difícil da temporada (~60% no teste, contra 68,5% na média). Mesmo assim, o resultado aponta dois limites reais: o modelo não sabe de **lesões** e o Elo demora a reagir a times que mudaram muito nas férias. Os dois estão em [próximos passos](#limitações-e-próximos-passos).

## Simulação do título

`iknowball titulo` joga o resto da temporada 10 mil vezes (Monte Carlo):

1. **Temporada regular:** cada jogo que falta no calendário oficial (`ScheduleLeagueV2`) é sorteado com a probabilidade da logística, incluindo o back-to-back tirado do calendário.
2. **Elo quente:** dentro de cada simulação, quem vence sobe de Elo. Assim um time pode embalar ou afundar ao longo dos meses e a incerteza não fica subestimada.
3. **Play-in** (7º a 10º de cada conferência), **playoffs** em séries de melhor de 7 (formato 2-2-1-1-1, mando para a melhor campanha) e **final**.
4. A chance de título é a fração das simulações em que o time foi campeão.

![Chance de título](docs/img/titulo.png)

Retrato de 05/12/2026 (899 jogos por simular): SAS 24%, HOU 14%, BOS 12%, DET 11%. PHI tem a melhor campanha do Leste (18-6) mas só 3%: começou a temporada com Elo abaixo da média (1508) e vence apertado (saldo médio de +1,6 por jogo, contra +10,4 do SAS). O Elo dá mais peso a vitórias por muitos pontos, então vencer apertado sobe pouco a nota. A tabela completa (vitórias projetadas, playoffs, final de conferência, final, título) fica em `data/titulo.csv`.

**Simplificações:** desempate por sorteio; a forma recente fica congelada no valor de hoje (só o Elo evolui); playoffs usam o modelo da temporada regular; 2 jogos da NBA Cup sem adversário definido ficam fora.

## Bot no Telegram

```
Telegram ──> Hermes Agent (LLM + terminal) ──> skill nba-prever ──> uv run iknowball prever --data hoje
                                            └─> skill nba-titulo ──> uv run iknowball titulo
```

O [Hermes Agent](https://github.com/NousResearch/hermes-agent) (Nous Research, MIT) é um agente de IA com gateway para Telegram. Ele não calcula nada: lê a pergunta, escolhe uma das duas **skills** do projeto (`hermes/`), roda o comando do `iknowball` no terminal e resume a saída em português. As duas perguntas são separadas de propósito: "quem ganha hoje?" responde só os jogos (favorito, probabilidade, saldo esperado e o porquê); "quem é o favorito ao título?" responde só a simulação.

Exemplo de saída do `prever` que o bot resume:

```
Jogos de 06/12/2026:
  PHX @ HOU:  HOU 75%, por ~8 pontos
      por quê: Elo maior (1652 x 1505); HOU joga em casa
  LAL @ OKC:  LAL 53%, por ~1 ponto
      por quê: Elo maior (1614 x 1547); melhor fase (saldo +3.4 x -0.8 nos últimos 10)
```

O "por quê" vem dos pesos da logística: as duas parcelas que mais empurram a chance para o lado do favorito.

**LLM usado na demo:** `nvidia/nemotron-3-ultra-550b-a55b:free` via [OpenRouter](https://openrouter.ai) (gratuito, com limite de requisições). Alternativa paga e barata: `anthropic/claude-haiku-5.5` (menos de US$ 0,01 por pergunta). Trocar: `hermes config set model.default <modelo> && hermes gateway restart`.

**Instalação** (precisa de uma chave de LLM e de um bot criado no @BotFather):

```bash
curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash   # instala o Hermes
hermes setup                      # escolhe o provedor de LLM (OpenRouter, Anthropic, Nous Portal...)
bash hermes/instalar.sh           # copia as 2 skills para ~/.hermes/skills/nba/ com o caminho deste repo
hermes skills list                # confere se nba-prever e nba-titulo aparecem
hermes chat -q "quem ganha hoje?" # testa no terminal antes do Telegram
```

Em `~/.hermes/.env`, coloque `TELEGRAM_BOT_TOKEN=<token do BotFather>` e `TELEGRAM_ALLOWED_USERS=<seu id numérico, do @userinfobot>` (só quem estiver na lista conversa com o bot). Depois rode `hermes gateway`.

## Como executar

### Opção 1: Google Colab (sem instalar nada)

Clique em **Abrir no Colab** no topo. A primeira célula clona o repositório e instala o pacote; depois é só *Ambiente de execução > Executar tudo*. O notebook usa o snapshot `data/jogos.csv` e não precisa de internet além do clone.

### Opção 2: local

Requisitos: Python 3.11+ e [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ifsc-sj-projetos-ia/2026-2-i-know-ball
cd 2026-2-i-know-ball
uv sync                      # cria o ambiente e instala tudo (versões travadas no uv.lock)
uv run pytest                # 11 testes, incluindo os de vazamento
uv run iknowball teste       # reproduz a nota final do README
uv run jupyter lab notebooks/iknowball.ipynb
```

### Comandos

| Comando | O que faz | Internet |
|---|---|---|
| `uv run iknowball resumo` | jogos e vantagem de casa por temporada | não |
| `uv run iknowball elo` | acerto do Elo por temporada e ranking atual | não |
| `uv run iknowball grade-elo` | grade de bônus de casa x K do Elo | não |
| `uv run iknowball ablation` | tira um grupo de features por vez | não |
| `uv run iknowball treinar` | logística x baselines na validação, com os pesos | não |
| `uv run iknowball comparar` | logística x gradient boosting e análise de erros | não |
| `uv run iknowball teste` | nota final no teste 2025-26 | não |
| `uv run iknowball saldo` | experimento: regressão do saldo x logística | não |
| `uv run iknowball titulo --sem-atualizar` | simulação do título com os CSVs salvos | não |
| `uv run iknowball baixar` | baixa tudo de novo da nba_api (~1 min) | sim |
| `uv run iknowball prever [--data hoje\|amanha\|AAAA-MM-DD]` | atualiza a temporada e prevê os jogos do dia, com saldo esperado e motivo (padrão: amanhã) | sim |
| `uv run iknowball conferir` | compara as previsões guardadas com os resultados | sim |
| `uv run iknowball titulo` | atualiza jogos e calendário e simula o título (10 mil simulações, ~10 s) | sim |

Os comandos offline usam o snapshot versionado e reproduzem exatamente os números deste README (semente 42). `prever` e `conferir` atualizam `data/jogos.csv` com os jogos novos da temporada atual, o que não altera treino, validação nem teste.

## Estrutura do repositório

```
src/iknowball/
  dados.py       coleta (nba_api) e tratamento: 2 linhas por jogo -> mandante x visitante
  features.py    Elo, janelas dos últimos 10 jogos, descanso, tabela do modelo
  modelo.py      divisão temporal, logística, gradient boosting, métricas, calibração, grades
  previsao.py    calendário do dia, previsão ao vivo com saldo e motivo, conferência
  simulacao.py   Monte Carlo do resto da temporada, play-in e playoffs
  cli.py         comandos `uv run iknowball <cmd>`
hermes/                      skills do Hermes Agent (nba-prever, nba-titulo) e instalar.sh
notebooks/iknowball.ipynb   passo a passo executável, gera as figuras de docs/img
tests/                       tratamento dos dados, vazamento, conferência, motivo, simulação
data/jogos.csv               snapshot dos jogos
data/calendario.csv          calendário da temporada atual (para a simulação)
data/previsoes.csv           previsões ao vivo, gravadas antes dos jogos
data/titulo.csv              última simulação do título
docs/apresentacao.pdf        slides da apresentação
RELATORIO.md                 escopo, requisitos e análise ética
```

```
nba_api ──> data/jogos.csv ──> montar_jogos ──> Elo + janelas ──> logística ──> P(mandante vence)
                                                                        │
                                   calendário do dia (ScoreboardV3) ────┼──> prever ──> previsoes.csv ──> conferir
                          calendário da temporada (ScheduleLeagueV2) ───┴──> titulo ──> titulo.csv
                                                    Telegram ──> Hermes ──> prever / titulo
```

## Limitações e próximos passos

Discussão completa no [RELATORIO.md](RELATORIO.md#3-análise-ética-e-limitações). Em resumo:

- **Lesões e escalação** não entram no modelo, e são a principal fonte das zebras.
- **Playoffs** ficam fora do treino.
- **Concept drift:** a vantagem de casa e o estilo de jogo mudam com o tempo; o modelo precisa ser re-treinado a cada temporada.

- **Simulação:** desempate por sorteio, forma congelada e playoffs com o modelo da temporada regular.

Próximos passos:

- **Começo de temporada:** testar, na validação, uma volta maior para a média na virada de temporada ou um K maior nos primeiros jogos, para o Elo reagir mais rápido a times que mudaram nas férias.
- Comparar o Brier do modelo com o das **odds das casas** nos jogos ao vivo (as casas já precificam lesões).
- Features de **elenco e lesões** a partir do relatório oficial de lesões da NBA (PDFs desde 2021-22); proposta detalhada no [RELATORIO.md](RELATORIO.md#lesões-e-desfalques).

## Licença

[MIT](LICENSE). Os dados vêm do site público `stats.nba.com` e são usados aqui para fins educacionais.
