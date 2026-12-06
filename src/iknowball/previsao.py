"""Previsão dos jogos de um dia: calendário da nba_api + estado atual de cada time + modelo final."""
from datetime import date, datetime, timedelta
from math import prod

import pandas as pd
from nba_api.stats.endpoints import scoreboardv3

from iknowball import dados, features, modelo

CSV_PREVISOES = dados.RAIZ / "data" / "previsoes.csv"
NAO_COMECOU = 1  # gameStatus: 1 = agendado, 2 = em andamento, 3 = encerrado


def calendario(dia):
    """Jogos marcados para `dia`, com mandante, visitante e status."""
    jogos = scoreboardv3.ScoreboardV3(game_date=dia.isoformat(), league_id="00", timeout=30).get_dict()
    return [{
        "id_jogo": j["gameId"],
        "mandante": j["homeTeam"]["teamTricode"],
        "visitante": j["awayTeam"]["teamTricode"],
        "status": j["gameStatus"],
        "neutro": bool(j.get("isNeutral")),
    } for j in jogos["scoreboard"]["games"]]


def _completas(tab):
    # Para prever de verdade, treina com todas as temporadas completas (2015-16 a 2025-26).
    # A nota honesta do modelo continua vindo do teste, medido com um modelo que não viu 2025-26.
    return tab[tab["temporada"].isin(modelo.TREINO + modelo.VALIDACAO + modelo.TESTE)]


def treinar_final(tab):
    return modelo.treinar_logistica(_completas(tab))


def motivo(jogo, reg):
    """Até 2 razões que mais empurram a chance para o lado do favorito, a partir dos pesos da logística."""
    base, pesos = modelo.pesos_brutos(reg)
    lado = 1 if jogo["favorito"] == jogo["mandante"] else -1  # contribuição positiva = a favor do mandante
    fav, rival = (jogo["mandante"], jogo["visitante"])[::lado]
    elo_fav, elo_rival = (jogo["elo_m"], jogo["elo_v"])[::lado]
    forma_fav, forma_rival = (jogo["saldo10_m"], jogo["saldo10_v"])[::lado]
    cansado_rival = jogo["b2b_v"] if lado == 1 else jogo["b2b_m"]
    razoes = [
        (pesos["dif_elo"] * jogo["dif_elo"] * lado, f"Elo maior ({elo_fav:.0f} x {elo_rival:.0f})"),
        (pesos["dif_saldo10"] * jogo["dif_saldo10"] * lado,
         f"melhor fase (saldo {forma_fav:+.1f} x {forma_rival:+.1f} nos últimos 10)"),
        (base * lado if not jogo["neutro"] else 0, f"{fav} joga em casa"),
        ((pesos["b2b_v"] if lado == 1 else pesos["b2b_m"]) * cansado_rival * lado if cansado_rival else 0,
         f"{rival} jogou ontem"),
    ]
    return "; ".join(texto for peso, texto in sorted(razoes, reverse=True)[:2] if peso > 0)


def estado_dos_times(jogos):
    """Elo e forma (saldo médio nos últimos 10) de cada time depois do último jogo disputado (o 'agora')."""
    _, elo = features.calcular_elo(jogos)
    por_time = features.por_time(jogos)
    forma = por_time.groupby("time")["saldo"].apply(lambda s: s.tail(features.JANELA).mean())
    return elo, forma.to_dict()


def prever_dia(dia):
    jogos = dados.carregar_jogos()
    tab = features.montar_tabela(jogos)
    reg = treinar_final(tab)
    reg_saldo, _ = modelo.treinar_saldo(_completas(tab))
    elo, forma = estado_dos_times(jogos)
    jogaram_ontem = {t for j in calendario(dia - timedelta(days=1)) for t in (j["mandante"], j["visitante"])}

    linhas = []
    for j in calendario(dia):
        if j["status"] != NAO_COMECOU:
            continue  # já começou: prever agora seria trapaça
        m, v = j["mandante"], j["visitante"]
        linhas.append({
            **j,
            "dif_elo": elo[m] - elo[v],
            "b2b_m": int(m in jogaram_ontem),
            "b2b_v": int(v in jogaram_ontem),
            "dif_saldo10": forma[m] - forma[v],
            "elo_m": elo[m], "elo_v": elo[v], "saldo10_m": forma[m], "saldo10_v": forma[v],
        })
    if not linhas:
        return pd.DataFrame()

    prev = pd.DataFrame(linhas)
    prev["prob_m"] = reg.predict_proba(prev[features.COLUNAS_MODELO])[:, 1]
    prev["favorito"] = prev["mandante"].where(prev["prob_m"] >= 0.5, prev["visitante"])
    prev["prob_favorito"] = prev["prob_m"].where(prev["prob_m"] >= 0.5, 1 - prev["prob_m"])
    prev["saldo_m"] = reg_saldo.predict(prev[features.COLUNAS_MODELO])  # pontos a favor do mandante
    prev["motivo"] = [motivo(j, reg) for _, j in prev.iterrows()]
    prev["data_jogo"] = dia.isoformat()
    prev["previsto_em"] = datetime.now().isoformat(timespec="seconds")
    return prev


def todos_favoritos(prev):
    """Chance de TODOS os favoritos vencerem: produto das chances (supondo jogos independentes)."""
    return prod(prev["prob_favorito"])


def salvar(prev):
    """Guarda a previsão para conferir depois. Se o jogo já foi previsto, mantém a primeira (a feita antes)."""
    cols = ["previsto_em", "data_jogo", "id_jogo", "mandante", "visitante", "neutro",
            *features.COLUNAS_MODELO, "prob_m", "favorito", "prob_favorito", "saldo_m"]
    novas = prev[cols]
    if CSV_PREVISOES.exists():
        antigas = pd.read_csv(CSV_PREVISOES, dtype={"id_jogo": str})
        novas = pd.concat([antigas, novas[~novas["id_jogo"].isin(antigas["id_jogo"])]])
    novas.to_csv(CSV_PREVISOES, index=False)


def conferir(previsoes, bruto):
    """Junta cada previsão com o resultado real. Jogos ainda sem resultado ficam de fora."""
    # Resultado pela linha do mandante no CSV bruto: funciona até para quadra neutra (que o montar_jogos descarta).
    res = bruto.rename(columns={"GAME_ID": "id_jogo", "TEAM_ABBREVIATION": "mandante"})
    res = res.assign(mandante_venceu=(res["WL"] == "W").astype(int))
    jogo = previsoes.merge(res[["id_jogo", "mandante", "mandante_venceu"]], on=["id_jogo", "mandante"])
    jogo["vencedor"] = jogo["mandante"].where(jogo["mandante_venceu"] == 1, jogo["visitante"])
    jogo["acertou"] = jogo["favorito"] == jogo["vencedor"]
    return jogo


def carregar_conferencia():
    previsoes = pd.read_csv(CSV_PREVISOES, dtype={"id_jogo": str})
    bruto = pd.read_csv(dados.CSV_JOGOS, dtype={"GAME_ID": str})
    return conferir(previsoes, bruto), len(previsoes)


def amanha():
    return date.today() + timedelta(days=1)
