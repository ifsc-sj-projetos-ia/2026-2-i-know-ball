---
name: nba-prever
description: quem ganha hoje/amanhã, jogos da NBA do dia. Não é título.
version: 1.0.0
metadata:
  hermes:
    category: nba
    requires_toolsets: [terminal]
---
# NBA: quem ganha hoje

## Quando usar
O usuário pergunta quem ganha hoje ou amanhã, quais são os jogos da NBA, ou pede o palpite de um jogo do dia.
NÃO usar para chance de título ou campeão (isso é a skill `nba-titulo`).

## Procedimento
1. Escolha o dia: "hoje" -> `--data hoje`; "amanhã" ou sem dia -> `--data amanha`; data específica -> `--data AAAA-MM-DD`.
2. Rode no terminal: `UV run --directory IKNOWBALL_DIR iknowball prever --data hoje`
3. Responda em português, um jogo por linha: favorito, probabilidade, saldo esperado e o "por quê" que a saída traz.
   Feche com a linha "Chance de TODOS os favoritos vencerem".
4. Termine com: "Probabilidades de um modelo estatístico, sem lesões. Não é recomendação de aposta."

## Cuidados
- Não fale de chance de título nem rode `iknowball titulo` nesta resposta.
- Não invente números: use só o que o comando imprimiu.
- "Nenhum jogo ainda não começado" = os jogos do dia já começaram ou não há jogos; ofereça prever amanhã.
