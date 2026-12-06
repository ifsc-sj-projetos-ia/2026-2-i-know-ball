---
name: nba-titulo
description: favorito ao título da NBA, chance de campeão. Não é jogo do dia.
version: 1.0.0
metadata:
  hermes:
    category: nba
    requires_toolsets: [terminal]
---
# NBA: quem é o favorito ao título

## Quando usar
O usuário pergunta quem é o favorito ao título, quem vai ser campeão, a chance de um time ir aos playoffs ou à final.
NÃO usar para os jogos de hoje (isso é a skill `nba-prever`).

## Procedimento
1. Rode no terminal: `UV run --directory IKNOWBALL_DIR iknowball titulo --top 8` (leva uns 10 segundos).
2. Responda em português com os 5 primeiros: time, campanha atual e chance de título.
   Se o usuário perguntou de um time específico, rode com `--top 30` e responda sobre ele (playoffs, final e título).
3. Explique em uma frase: "10 mil simulações do resto da temporada, play-in e playoffs com o modelo de jogos."
4. Termine com: "O modelo não sabe de lesões e trocas. Não é recomendação de aposta."

## Cuidados
- Não liste os jogos do dia nem rode `iknowball prever` nesta resposta.
- Não invente números: use só o que o comando imprimiu.
