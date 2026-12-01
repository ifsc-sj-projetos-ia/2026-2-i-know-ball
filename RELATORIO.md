# Relatório: I Know Ball

Projeto final de Introdução à Ciência de Dados (ADS, IFSC São José, 2026.2). Detalhes técnicos, resultados completos e instruções de execução estão no [README](README.md).

## 1. Escopo

**Problema.** Estimar, antes de cada jogo da temporada regular da NBA, a probabilidade de vitória do mandante, usando só dados públicos de jogos anteriores.

**Dentro do escopo**

- Coleta e tratamento dos jogos de 2014-15 em diante (`stats.nba.com`, via `nba_api`).
- Features sem vazamento: Elo, forma nos últimos 10 jogos, back-to-back.
- Classificação binária com probabilidade (regressão logística), comparada com dois baselines e com um modelo alternativo (gradient boosting).
- Avaliação em divisão temporal, com teste usado uma única vez, e validação ao vivo na temporada 2026-27.
- Previsão dos jogos de um dia e conferência posterior, por linha de comando.

**Fora do escopo**

- Lesões, escalações e notícias.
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

**Requisitos não funcionais:** reprodutibilidade (snapshot versionado, `uv.lock`, semente 42, notebook executável no Colab), testes automatizados (`pytest`), código aberto (MIT).

## 3. Análise ética e limitações

### Incentivo a apostas

Um sistema que dá "a chance de cada time vencer" pode ser usado como gatilho para apostar, e apostas esportivas têm risco real de vício e perda financeira. Cuidados adotados:

- O projeto **não recomenda apostas**, não calcula valor esperado contra odds e não se integra a nenhuma casa.
- O README mostra que o modelo fica **no máximo empatado** com o mercado. Uma margem típica de ~4% por jogo, e ~12% numa múltipla de 3 jogos, faz com que apostar seguindo o modelo tenha **retorno esperado negativo**.
- A saída sempre mostra a probabilidade, e não "vai ganhar". Um favorito de 70% perde 3 de cada 10 jogos, e o próprio log ao vivo mostra zebras.

### Viés temporal (concept drift)

O basquete muda: a vantagem de casa caiu de ~59% para ~55% em poucas temporadas, e o volume de arremessos de 3 mudou o jogo. Um modelo treinado no passado fica desatualizado.

- Mitigações: período restrito a 2014-15 em diante, divisão temporal (nunca aleatória), bônus de casa recalibrado e re-treino a cada temporada.
- Risco residual: mudanças de regra ou eventos atípicos (2020-21 sem torcida) degradam o modelo até haver dados novos.

### Lesões e informação ausente

O modelo não sabe quem vai jogar. Se a estrela de um time está fora, a probabilidade fica errada, e é daí que vem boa parte das zebras. Ele também não vê trocas recentes nem times poupando jogadores. Isso aparece nos dados: o acerto cai para ~60% em dezembro e janeiro.

**Uso responsável:** as probabilidades refletem o desempenho recente dos times e não substituem informação atual sobre o elenco.

### Viés de avaliação

- **Tunar no teste** inflaria a nota. O teste 2025-26 foi usado uma vez, depois de todas as escolhas. Quando o Elo puro empatou com o modelo final, nada foi trocado.
- **Amostra ao vivo pequena:** dezenas de jogos oscilam ±13 pontos só por acaso. Os números ao vivo são reportados com essa ressalva, e não como nota do modelo.

### Privacidade e dados

Os dados são estatísticas públicas de times, sem dados pessoais sensíveis. Não há coleta de dados de usuários. A fonte (`stats.nba.com`) é usada para fins educacionais, com pausas entre requisições para não sobrecarregar o serviço.

### Outras limitações

- Playoffs ficam fora do treino; prever jogos de playoff com este modelo é uma extrapolação.
- Jogos em quadra neutra (cerca de 5 por temporada) ficam fora do treino.
- A previsão supõe jogos independentes, e a chance de "todos os favoritos vencerem" é só um produto de probabilidades.
