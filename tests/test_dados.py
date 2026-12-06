import pandas as pd

from iknowball.dados import ESTATISTICAS, montar_jogos


def _linha(jogo, time, matchup, wl, pts, tipo="Regular Season"):
    linha = {"GAME_ID": jogo, "GAME_DATE": "2026-11-01", "TEMPORADA": "2026-27", "TIPO": tipo,
             "TEAM_ABBREVIATION": time, "MATCHUP": matchup, "WL": wl}
    linha.update({e.upper(): 0 for e in ESTATISTICAS})
    linha["PTS"] = pts
    return linha


def test_junta_mandante_e_visitante():
    bruto = pd.DataFrame([
        _linha("1", "BOS", "BOS @ LAL", "W", 110),
        _linha("1", "LAL", "LAL vs. BOS", "L", 100),
    ])
    jogo = montar_jogos(bruto).iloc[0]
    assert (jogo.mandante, jogo.visitante) == ("LAL", "BOS")
    assert (jogo.pts_m, jogo.pts_v, jogo.saldo, jogo.mandante_venceu) == (100, 110, -10, 0)


def test_descarta_quadra_neutra():
    bruto = pd.DataFrame([
        _linha("1", "MIA", "MIA @ WAS", "W", 118),
        _linha("1", "WAS", "MIA @ WAS", "L", 98),
    ])
    assert montar_jogos(bruto).empty


def test_descarta_playoffs():
    bruto = pd.DataFrame([
        _linha("1", "LAL", "LAL vs. BOS", "W", 100),
        _linha("1", "BOS", "BOS @ LAL", "L", 90),
        _linha("2", "LAL", "LAL vs. BOS", "W", 100, tipo="Playoffs"),
        _linha("2", "BOS", "BOS @ LAL", "L", 90, tipo="Playoffs"),
    ])
    assert montar_jogos(bruto)["id_jogo"].tolist() == ["1"]


def test_elo_usa_so_o_passado():
    from iknowball.features import ELO_INICIAL, calcular_elo
    bruto = pd.DataFrame([
        _linha("1", "LAL", "LAL vs. BOS", "W", 120), _linha("1", "BOS", "BOS @ LAL", "L", 100),
        _linha("2", "LAL", "LAL vs. BOS", "W", 120), _linha("2", "BOS", "BOS @ LAL", "L", 100),
    ])
    elo, _ = calcular_elo(montar_jogos(bruto))
    assert elo.iloc[0].elo_m == elo.iloc[0].elo_v == ELO_INICIAL  # 1º jogo: ninguém sabe nada ainda
    assert elo.iloc[1].elo_m > ELO_INICIAL > elo.iloc[1].elo_v  # 2º jogo já reflete a vitória do 1º


def test_janela_nao_inclui_o_proprio_jogo():
    from iknowball.features import calcular_janelas
    bruto = pd.DataFrame([
        _linha("1", "LAL", "LAL vs. BOS", "W", 120), _linha("1", "BOS", "BOS @ LAL", "L", 100),
        _linha("2", "LAL", "LAL vs. BOS", "L", 90), _linha("2", "BOS", "BOS @ LAL", "W", 100),
    ])
    jan = calcular_janelas(montar_jogos(bruto))
    assert pd.isna(jan.iloc[0].saldo10_m)  # antes do 1º jogo não há passado
    assert jan.iloc[1].saldo10_m == 20  # no 2º jogo só entra o +20 do 1º, não o -10 do próprio jogo


def test_conferir_pega_vencedor_e_ignora_jogo_sem_resultado():
    from iknowball.previsao import conferir
    previsoes = pd.DataFrame({
        "id_jogo": ["1", "2"], "data_jogo": ["2026-11-24"] * 2, "mandante": ["ORL", "WAS"], "visitante": ["DET", "BOS"],
        "prob_m": [0.37, 0.19], "favorito": ["DET", "BOS"], "prob_favorito": [0.63, 0.81],
    })
    bruto = pd.DataFrame([
        _linha("1", "ORL", "ORL vs. DET", "W", 110),
        _linha("1", "DET", "DET @ ORL", "L", 100),
    ])
    jogo = conferir(previsoes, bruto)
    assert len(jogo) == 1
    assert (jogo.iloc[0].vencedor, jogo.iloc[0].acertou) == ("ORL", False)


def test_calibracao_olha_pelo_lado_do_favorito():
    from iknowball.modelo import calibracao
    # 0,3 para o mandante = 70% para o visitante; o visitante venceu (y=0), então o favorito acertou.
    faixas = calibracao([0, 1], [0.3, 0.75])
    assert faixas[2] == {"faixa": "70%-80%", "jogos": 2, "previsto": 0.725, "real": 1.0}


def _tabela_sintetica(n=400, semente=0):
    import numpy as np
    rng = np.random.default_rng(semente)
    tab = pd.DataFrame({"dif_elo": rng.normal(0, 100, n), "b2b_m": rng.integers(0, 2, n),
                        "b2b_v": rng.integers(0, 2, n), "dif_saldo10": rng.normal(0, 5, n)})
    tab["saldo"] = 2 + 0.04 * tab["dif_elo"] + rng.normal(0, 12, n)
    tab["mandante_venceu"] = (tab["saldo"] > 0).astype(int)
    return tab


def test_pesos_brutos_reproduzem_a_logistica():
    import numpy as np
    from iknowball.features import COLUNAS_MODELO
    from iknowball.modelo import pesos_brutos, treinar_logistica
    tab = _tabela_sintetica()
    reg = treinar_logistica(tab)
    base, pesos = pesos_brutos(reg)
    z = base + sum(pesos[c] * tab[c] for c in COLUNAS_MODELO)
    assert np.allclose(1 / (1 + np.exp(-z)), reg.predict_proba(tab[COLUNAS_MODELO])[:, 1])


def test_motivo_fala_do_lado_do_favorito():
    from iknowball.modelo import treinar_logistica
    from iknowball.previsao import motivo
    reg = treinar_logistica(_tabela_sintetica())
    jogo = {"mandante": "WAS", "visitante": "BOS", "favorito": "BOS", "neutro": False,
            "dif_elo": -200, "elo_m": 1350, "elo_v": 1550, "b2b_m": 1, "b2b_v": 0,
            "dif_saldo10": -8, "saldo10_m": -5, "saldo10_v": 3}
    texto = motivo(jogo, reg)
    assert texto.startswith("Elo maior (1550 x 1350)")
    assert "WAS joga em casa" not in texto  # mando ajuda o rival, não entra como motivo do favorito


def test_restantes_tira_jogados_e_marca_back_to_back():
    from iknowball.simulacao import restantes
    cal = pd.DataFrame({"id_jogo": ["1", "2", "3"], "data": ["2026-12-01", "2026-12-02", "2026-12-02"],
                        "mandante": ["BOS", "LAL", "MIA"], "visitante": ["NYK", "BOS", "DEN"]})
    bruto = pd.DataFrame({"GAME_ID": ["1", "1"]})
    falta = restantes(cal, bruto)
    assert falta["id_jogo"].tolist() == ["2", "3"]
    assert falta[["b2b_m", "b2b_v"]].values.tolist() == [[0, 1], [0, 0]]  # BOS jogou dia 1


def test_simulacao_tem_um_campeao_e_16_vagas():
    import numpy as np
    from iknowball.modelo import treinar_logistica
    from iknowball.simulacao import TIMES, simular
    reg = treinar_logistica(_tabela_sintetica())
    elo = {t: 1500 + 10 * i for i, t in enumerate(TIMES)}
    forma = {t: 0.0 for t in TIMES}
    vit, der = np.full(30, 10), np.full(30, 10)
    falta = pd.DataFrame({"mandante": ["BOS"], "visitante": ["LAL"], "b2b_m": [0], "b2b_v": [0]})
    tab = simular(reg, elo, forma, vit, der, falta, n=500)
    assert np.isclose(tab["titulo"].sum(), 1) and np.isclose(tab["final"].sum(), 2)
    assert np.isclose(tab["final_conf"].sum(), 4) and np.isclose(tab["playoffs"].sum(), 16)
    assert tab.iloc[0]["time"] in TIMES[-3:]  # os 3 maiores Elos do exemplo (SAC, SAS, UTA)
