# Relatório: I Know Ball

Projeto final de Introdução à Ciência de Dados (ADS, IFSC São José, 2026.2). Detalhes técnicos, resultados completos e instruções de execução estão no [README](README.md).

## 1. Escopo

**Problema.** Estimar, antes de cada jogo da temporada regular da NBA, a probabilidade de vitória do mandante, usando só dados públicos de jogos anteriores.

**Dentro do escopo**

- Coleta e tratamento dos jogos de 2014-15 em diante (`stats.nba.com`, via `nba_api`).
- Features sem vazamento: Elo, forma nos últimos 10 jogos, back-to-back. O Elo é calculado por nós a partir dos placares, com a fórmula publicada pelo FiveThirtyEight ([How We Calculate NBA Elo Ratings](https://fivethirtyeight.com/features/how-we-calculate-nba-elo-ratings/)): um método já validado aplicado aos nossos dados.
- Classificação binária com probabilidade (regressão logística), comparada com dois baselines e com um modelo alternativo (gradient boosting).
- Avaliação em divisão temporal, com teste usado uma única vez, e validação ao vivo na temporada 2026-27.
- Previsão dos jogos de um dia (probabilidade, saldo esperado e motivo) e conferência posterior, por linha de comando.
- Experimento de regressão do saldo de pontos, comparado com a classificação.
- Simulação de Monte Carlo do resto da temporada, play-in e playoffs, para estimar a chance de título.
- Interface em linguagem natural no Telegram, via Hermes Agent, com duas perguntas separadas: jogos do dia e favorito ao título.

**Fora do escopo**

- Lesões, escalações e notícias (proposta de extensão na seção 4).
- Playoffs no treino (a dinâmica e o volume de jogos são outros).
- Recomendação de apostas ou cálculo de valor esperado contra odds.
- Previsão de placar exato.

**Critério de sucesso.** Superar com folga o baseline "mandante sempre vence", ter probabilidades calibradas e chegar perto do teto realista das casas de apostas (~68-70% de acerto). Resultado no teste 2025-26: 68,5% de acerto contra 55,4% do baseline, log loss 0,596, boa calibração. Critério atendido, com a ressalva de que o Elo puro teve desempenho equivalente (seção 3).

## 2. Requisitos funcionais

| ID | Requisito | Onde |
|---|---|---|
| RF01 | Baixar todos os jogos desde 2014-15 e salvar um snapshot versionado | `iknowball baixar`, `dados.baixar` |
| RF02 | Atualizar só a temporada em andamento, sem alterar as temporadas fechadas | `dados.atualizar` |
| RF03 | Transformar os dados em 1 linha por jogo (mandante x visitante), excluindo quadra neutra e jogos em andamento | `dados.montar_jogos` |
| RF04 | Calcular as features usando só jogos anteriores à data de cada partida | `features.montar_tabela`; garantido por testes |
| RF05 | Treinar e avaliar com divisão temporal (treino, validação, teste, ao vivo) | `modelo.dividir`, `iknowball treinar` |
| RF06 | Comparar o modelo com baselines e com um modelo alternativo | `iknowball comparar` |
| RF07 | Medir a nota final no conjunto de teste, uma única vez | `iknowball teste` |
| RF08 | Prever os jogos de uma data, mostrando favorito e probabilidade, e ignorar jogos já iniciados | `iknowball prever` |
| RF09 | Registrar cada previsão antes do jogo, sem sobrescrever a primeira | `data/previsoes.csv` |
| RF10 | Conferir as previsões com os resultados reais e calcular acerto, Brier e log loss | `iknowball conferir` |
| RF11 | Reproduzir toda a análise sem internet, a partir do snapshot | `notebooks/iknowball.ipynb` |
| RF12 | Mostrar, para cada jogo previsto, o saldo esperado e o motivo do favoritismo | `iknowball prever`, `previsao.motivo` |
| RF13 | Simular o resto da temporada, play-in e playoffs e estimar a chance de playoffs, final e título de cada time | `iknowball titulo`, `simulacao.py` |
| RF14 | Responder "quem ganha hoje?" e "quem é o favorito ao título?" no Telegram, sem misturar as duas respostas | `hermes/` (skills do Hermes Agent) |
| RF15 | Restringir o bot a usuários autorizados | `TELEGRAM_ALLOWED_USERS` do Hermes |

**Requisitos não funcionais:** reprodutibilidade (snapshot versionado, `uv.lock`, semente 42, notebook executável no Colab), testes automatizados (`pytest`), código aberto (MIT).

## 3. Análise ética e limitações

### Incentivo a apostas

Um sistema que dá "a chance de cada time vencer" pode ser usado como gatilho para apostar, e apostas esportivas têm risco real de vício e perda financeira. Cuidados adotados:

- O projeto **não recomenda apostas**, não calcula valor esperado contra odds e não se integra a nenhuma casa.
- O README mostra que o modelo fica **no máximo empatado** com o mercado. Uma margem típica de ~4% por jogo, e ~12% numa múltipla de 3 jogos, faz com que apostar seguindo o modelo tenha **retorno esperado negativo**.
- A saída sempre mostra a probabilidade, e não "vai ganhar". Um favorito de 70% perde 3 de cada 10 jogos, e o próprio log ao vivo mostra zebras.

No bot, as duas skills mandam encerrar toda resposta com "não é recomendação de aposta", e a resposta traz a probabilidade e o motivo, não uma ordem de "aposte em X".

### Viés temporal (concept drift)

O basquete muda: a vantagem de casa caiu de ~59% para ~55% em poucas temporadas, e o volume de arremessos de 3 mudou o jogo. Um modelo treinado no passado fica desatualizado.

- Mitigações: período restrito a 2014-15 em diante, divisão temporal (nunca aleatória), bônus de casa recalibrado e re-treino a cada temporada.
- Risco residual: mudanças de regra ou eventos atípicos (2020-21 sem torcida) degradam o modelo até haver dados novos.

### Lesões e informação ausente

O modelo não sabe quem vai jogar. Se a estrela de um time está fora, a probabilidade fica errada, e é daí que vem boa parte das zebras. Ele também não vê trocas recentes nem times poupando jogadores. Isso aparece nos dados: o acerto cai para ~60% em dezembro e janeiro.

**Uso responsável:** as probabilidades refletem o desempenho recente dos times e não substituem informação atual sobre o elenco.

A [seção 4](#lesões-e-desfalques) descreve uma fonte oficial para incluir desfalques no modelo.

### Viés de avaliação

- **Tunar no teste** inflaria a nota. O teste 2025-26 foi usado uma vez, depois de todas as escolhas. Quando o Elo puro empatou com o modelo final, nada foi trocado.
- **Amostra ao vivo pequena:** dezenas de jogos oscilam ±13 pontos só por acaso. Os números ao vivo são reportados com essa ressalva, e não como nota do modelo.

### Privacidade e dados

Os dados são estatísticas públicas de times, sem dados pessoais sensíveis. O projeto não guarda dados de usuários. A fonte (`stats.nba.com`) é usada para fins educacionais, com pausas entre requisições para não sobrecarregar o serviço.

O bot muda um pouco esse quadro: as mensagens do Telegram passam pelo provedor de LLM escolhido no Hermes (OpenRouter, Anthropic etc.), sujeitas à política de privacidade dele. Por isso o bot fica restrito a uma lista de usuários (`TELEGRAM_ALLOWED_USERS`), e o LLM só escolhe e resume: os números vêm sempre do comando `iknowball`, nunca são gerados pelo modelo de linguagem. Um risco residual é o LLM resumir errado; as skills pedem para usar só os números impressos.

### Outras limitações

- Playoffs ficam fora do treino; prever jogos de playoff com este modelo é uma extrapolação.
- Jogos em quadra neutra (cerca de 5 por temporada) ficam fora do treino.
- A previsão supõe jogos independentes, e a chance de "todos os favoritos vencerem" é só um produto de probabilidades.
- Na simulação do título, erros pequenos por jogo se acumulam em quase 900 partidas. Desempate por sorteio, forma recente congelada e playoffs com o modelo da temporada regular são simplificações. A chance de título é um retrato do dia, não uma previsão firme.
- Validação ao vivo (até 05/12/2026): 15 acertos em 28 jogos (53,6%), abaixo do esperado pelo próprio modelo (18,7). A amostra é pequena e o começo de temporada é a fase mais difícil, mas a faixa de 70% ou mais (6 de 11) sugere excesso de confiança agora, provavelmente por lesões e por times que mudaram nas férias.

## 4. Trabalhos futuros

### Lesões e desfalques

**Motivação.** Na validação ao vivo (28 jogos entre 24/11 e 01/12/2026), os favoritos com 70% ou mais venceram 6 de 11 (55%), quando a previsão média era 77%. Essas zebras confiantes são as que mais pesam no log loss, e em várias delas o modelo não sabia quem estava fora.

**Fonte de dados: relatório oficial de lesões da NBA.** A liga não tem uma API de lesões documentada, mas publica o *Official Injury Report*, de preenchimento obrigatório para todos os times:

- **Regra:** até 17h (horário local) da véspera de cada jogo, o time informa o status de todo jogador que pode desfalcar (Out, Doubtful, Questionable, Probable, Available) e o motivo. No segundo jogo de um back-to-back, o prazo é 13h do próprio dia.
- **Formato:** PDFs publicados em vários horários ao longo do dia, com data, confronto, time, jogador, status e motivo. Índice em [official.nba.com/nba-injury-report](https://official.nba.com/nba-injury-report). Os arquivos seguem o padrão `ak-static.cms.nba.com/referee/injury/Injury-Report_AAAA-MM-DD_05_00PM.pdf` (em 2025-26 era `..._05PM.pdf`); os dois formatos foram testados e respondem.
- **Histórico:** disponível desde a temporada 2021-22, sem pré-temporada e com algumas lacunas.
- **Leitura em Python:** [`nbainjuries`](https://github.com/mxufc29/nbainjuries) (MIT, histórico desde 2021-22, depende de Java por causa do tabula-py) ou [`nba-injury-report`](https://github.com/mkeenan195/nba-injury-report) (AGPL-3.0, mais restritiva que a licença MIT do projeto). Outra opção é baixar o PDF e extrair a tabela com `pdfplumber`, sem dependência de Java.

**Proposta de feature.**

1. Para cada jogo, usar o último relatório publicado **antes** do horário da previsão, para não vazar informação do futuro.
2. Converter a lista de desfalques em impacto: somar a fração de minutos (ou o saldo por minuto) que cada jogador Out ou Doubtful teve nos jogos anteriores, com dados de jogadores do próprio `nba_api`. Questionable entra com peso parcial.
3. Criar `dif_desfalque` (desfalque do visitante menos o do mandante) e comparar o modelo com e sem a feature, na mesma divisão temporal e com a mesma métrica (log loss).

**Dificuldades previstas.**

- **Menos dados de treino:** o histórico começa em 2021-22, então sobram três temporadas de treino antes da validação 2024-25.
- **Contagem dupla:** uma lesão longa já derruba o Elo e a forma recente. O ganho esperado vem dos desfalques **novos**, que os números ainda não refletem.
- **Horário da previsão:** o `prever` roda na véspera, às vezes antes do relatório definitivo. Seria preciso rodar perto do jogo ou atualizar a previsão.
- **O mercado já usa essa informação:** comparar com as odds das casas mostra quanto do erro atual é falta de informação sobre lesões e quanto é acaso.
