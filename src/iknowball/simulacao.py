"""Monte Carlo: joga o resto da temporada e os playoffs milhares de vezes e conta quantas vezes cada time é campeão."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import scheduleleaguev2

from iknowball import dados, features, modelo, previsao

CSV_CALENDARIO = dados.RAIZ / "data" / "calendario.csv"
CSV_TITULO = dados.RAIZ / "data" / "titulo.csv"
SIMULACOES = 10_000

LESTE = ["ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NYK", "ORL", "PHI", "TOR", "WAS"]
OESTE = ["DAL", "DEN", "GSW", "HOU", "LAC", "LAL", "MEM", "MIN", "NOP", "OKC", "PHX", "POR", "SAC", "SAS", "UTA"]
TIMES = LESTE + OESTE  # posição na lista = coluna nas matrizes da simulação
IDX = {t: i for i, t in enumerate(TIMES)}
CASA_NA_SERIE = np.array([1, 1, 0, 0, 1, 0, 1])  # formato 2-2-1-1-1: jogos 1, 2, 5 e 7 na casa do melhor colocado


def baixar_calendario(destino=CSV_CALENDARIO):
    """Calendário completo da temporada regular atual (jogados e por jogar)."""
    ano = dados.temporada_atual()
    temporada = f"{ano}-{str(ano + 1)[-2:]}"
    d = scheduleleaguev2.ScheduleLeagueV2(season=temporada, league_id="00", timeout=60).get_dict()
    cal = pd.DataFrame([{
        "id_jogo": g["gameId"],
        "data": g["gameDateEst"][:10],
        "mandante": g["homeTeam"]["teamTricode"],
        "visitante": g["awayTeam"]["teamTricode"],
    } for dia in d["leagueSchedule"]["gameDates"] for g in dia["games"]])
    # 002 = temporada regular (001 é pré-temporada, 006 a final da NBA Cup, que não conta na tabela).
    # Jogos da NBA Cup ainda sem adversário definido ficam fora (são 2, cada time afetado termina com 81 jogos).
    cal = cal[cal["id_jogo"].str.startswith("002")].dropna(subset=["mandante", "visitante"])
    cal.to_csv(destino, index=False)
    return cal


def restantes(cal, bruto):
    """Jogos ainda sem resultado, com o back-to-back tirado do calendário (quem jogou na véspera)."""
    cal = cal.assign(data=pd.to_datetime(cal["data"]))
    jogou = {(t, d) for d, m, v in zip(cal["data"], cal["mandante"], cal["visitante"]) for t in (m, v)}
    falta = cal[~cal["id_jogo"].isin(bruto["GAME_ID"])].sort_values(["data", "id_jogo"]).copy()
    ontem = falta["data"] - timedelta(days=1)
    falta["b2b_m"] = [int((t, d) in jogou) for t, d in zip(falta["mandante"], ontem)]
    falta["b2b_v"] = [int((t, d) in jogou) for t, d in zip(falta["visitante"], ontem)]
    return falta.reset_index(drop=True)


def vitorias_atuais(bruto):
    temporada = bruto[(bruto["TIPO"] == "Regular Season") & (bruto["TEMPORADA"] == bruto["TEMPORADA"].max())]
    v = temporada[temporada["WL"] == "W"].groupby("TEAM_ABBREVIATION").size()
    d = temporada[temporada["WL"] == "L"].groupby("TEAM_ABBREVIATION").size()
    return np.array([v.get(t, 0) for t in TIMES]), np.array([d.get(t, 0) for t in TIMES])


class Simulador:
    """Guarda o Elo de cada time em cada simulação (matriz simulações x 30) e decide jogos com a logística."""

    def __init__(self, reg, elo, forma, n, semente=modelo.SEMENTE):
        self.base, self.pesos = modelo.pesos_brutos(reg)
        self.elo = np.tile([elo[t] for t in TIMES], (n, 1)).astype(float)
        self.forma = np.array([forma[t] for t in TIMES])  # fica parada: só o Elo evolui durante a simulação
        self.rng = np.random.default_rng(semente)
        self.linhas = np.arange(n)

    def prob(self, m, v, b2b_m=0, b2b_v=0):
        """Chance do mandante m vencer v, em cada simulação. m e v: índice fixo ou um índice por simulação."""
        z = (self.base
             + self.pesos["dif_elo"] * (self.elo[self.linhas, m] - self.elo[self.linhas, v])
             + self.pesos["b2b_m"] * b2b_m + self.pesos["b2b_v"] * b2b_v
             + self.pesos["dif_saldo10"] * (self.forma[m] - self.forma[v]))
        return 1 / (1 + np.exp(-z))

    def jogo(self, m, v, b2b_m=0, b2b_v=0, atualizar_elo=False):
        p = self.prob(m, v, b2b_m, b2b_v)
        venceu = self.rng.random(len(self.linhas)) < p
        if atualizar_elo:
            # Elo "quente": quem vence na simulação sobe, então um time pode embalar ou afundar ao longo dos meses.
            # Sem isso as notas ficariam congeladas no valor de hoje e os favoritos pareceriam mais garantidos do que são.
            dif = self.elo[:, m] + features.ELO_MANDO - self.elo[:, v]
            ajuste = features.ELO_K * (venceu - features.prob_elo(dif))
            self.elo[:, m] += ajuste
            self.elo[:, v] -= ajuste
        return venceu

    def serie(self, a, b):
        """Melhor de 7, `a` com o mando. Jogar os 7 e ver quem venceu mais dá o mesmo vencedor e é mais simples."""
        vit_a = sum(np.where(casa, self.jogo(a, b), ~self.jogo(b, a)) for casa in CASA_NA_SERIE)
        return vit_a >= 4


def _confronto(a, b, seed_a, seed_b, partida):
    """Decide um confronto em que a e b variam por simulação. Mando para a melhor seed."""
    a_casa = seed_a < seed_b
    casa, fora = np.where(a_casa, a, b), np.where(a_casa, b, a)
    venceu_casa = partida(casa, fora)
    vencedor = np.where(venceu_casa, casa, fora)
    return vencedor, np.where(vencedor == a, seed_a, seed_b)


def playoffs_conferencia(sim, vitorias, times):
    """Play-in + 3 rodadas de playoffs de uma conferência. Devolve quem chegou em cada fase."""
    n = len(sim.linhas)
    cols = np.array([IDX[t] for t in times])
    desempate = sim.rng.random((n, len(cols))) * 0.1  # empate em vitórias vira sorteio (simplificação)
    ordem = cols[np.argsort(-(vitorias[:, cols] + desempate), axis=1)]  # ordem[:, 0] = 1º colocado

    # Play-in: 7x8, vencedor é a 7ª vaga. Perdedor de 7x8 encara o vencedor de 9x10 pela 8ª.
    s7, s8, s9, s10 = ordem[:, 6], ordem[:, 7], ordem[:, 8], ordem[:, 9]
    v78 = sim.jogo(s7, s8)
    setimo, perdedor78 = np.where(v78, s7, s8), np.where(v78, s8, s7)
    v910 = np.where(sim.jogo(s9, s10), s9, s10)
    oitavo = np.where(sim.jogo(perdedor78, v910), perdedor78, v910)

    seeds = [ordem[:, i] for i in range(6)] + [setimo, oitavo]
    numero = [np.full(n, i) for i in range(8)]
    chaves = [(0, 7), (3, 4), (1, 6), (2, 5)]  # 1x8 e 4x5 de um lado, 2x7 e 3x6 do outro
    rodada = [_confronto(seeds[i], seeds[j], numero[i], numero[j], sim.serie) for i, j in chaves]
    def proxima(x, y):  # x e y = (times, seeds) dos vencedores da rodada anterior
        return _confronto(x[0], y[0], x[1], y[1], sim.serie)

    semis = [proxima(rodada[0], rodada[1]), proxima(rodada[2], rodada[3])]
    campeao, _ = proxima(semis[0], semis[1])
    return {"playoffs": seeds, "final_conf": [semis[0][0], semis[1][0]], "campeao_conf": campeao}


def simular(reg, elo, forma, vit, der, falta, n=SIMULACOES):
    sim = Simulador(reg, elo, forma, n)
    vitorias = np.tile(vit, (n, 1))
    for j in falta.itertuples():
        m, v = IDX[j.mandante], IDX[j.visitante]
        venceu = sim.jogo(m, v, j.b2b_m, j.b2b_v, atualizar_elo=True)
        vitorias[:, m] += venceu
        vitorias[:, v] += ~venceu

    leste, oeste = playoffs_conferencia(sim, vitorias, LESTE), playoffs_conferencia(sim, vitorias, OESTE)
    cl, co = leste["campeao_conf"], oeste["campeao_conf"]
    # Final: mando para quem venceu mais na temporada regular.
    cl_casa = vitorias[sim.linhas, cl] >= vitorias[sim.linhas, co]
    casa, fora = np.where(cl_casa, cl, co), np.where(cl_casa, co, cl)
    campeao = np.where(sim.serie(casa, fora), casa, fora)

    def frequencia(listas):
        conta = np.zeros(len(TIMES))
        for times in listas:
            conta += np.bincount(times, minlength=len(TIMES))
        return conta / n

    return pd.DataFrame({
        "time": TIMES,
        "conferencia": ["Leste"] * 15 + ["Oeste"] * 15,
        "campanha": [f"{a}-{b}" for a, b in zip(vit, der)],
        "vitorias_proj": vitorias.mean(axis=0),
        "playoffs": frequencia(leste["playoffs"] + oeste["playoffs"]),
        "final_conf": frequencia(leste["final_conf"] + oeste["final_conf"]),
        "final": frequencia([cl, co]),
        "titulo": frequencia([campeao]),
    }).sort_values("titulo", ascending=False).reset_index(drop=True)


def chance_de_titulo(atualizar=True, n=SIMULACOES):
    if atualizar:
        dados.atualizar()
        cal = baixar_calendario()
    else:
        cal = pd.read_csv(CSV_CALENDARIO, dtype={"id_jogo": str})
    bruto = pd.read_csv(dados.CSV_JOGOS, dtype={"GAME_ID": str})
    jogos = dados.carregar_jogos()
    reg = previsao.treinar_final(features.montar_tabela(jogos))
    elo, forma = previsao.estado_dos_times(jogos)
    vit, der = vitorias_atuais(bruto)
    falta = restantes(cal, bruto)
    tabela = simular(reg, elo, forma, vit, der, falta, n)
    tabela.assign(simulado_em=date.today().isoformat()).to_csv(CSV_TITULO, index=False)
    return tabela, len(falta)
