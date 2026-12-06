"""Linha de comando: uv run iknowball <comando>"""
import argparse
from datetime import date

import pandas as pd

from iknowball import dados, features, modelo, previsao, simulacao


def cmd_baixar(_args):
    dados.baixar()


def cmd_resumo(_args):
    jogos = dados.carregar_jogos()
    por_temporada = jogos.groupby("temporada").agg(
        jogos=("saldo", "size"),
        mandante_vence=("mandante_venceu", "mean"),
        saldo_medio=("saldo", "mean"),
    )
    print(por_temporada.round(3).to_string())
    print(f"\n{len(jogos)} jogos de temporada regular, de {jogos['data'].min():%d/%m/%Y} a {jogos['data'].max():%d/%m/%Y}")


def cmd_elo(_args):
    jogos = dados.carregar_jogos()
    elo, notas = features.calcular_elo(jogos)
    jogos = jogos.join(elo)
    jogos = jogos[jogos["temporada"] != jogos["temporada"].min()]  # 1ª temporada é aquecimento: todos começam em 1500
    jogos["acerto_elo"] = (jogos["prob_elo_m"] > 0.5) == jogos["mandante_venceu"].astype(bool)
    jogos["brier_elo"] = (jogos["prob_elo_m"] - jogos["mandante_venceu"]) ** 2

    por_temporada = jogos.groupby("temporada").agg(
        mandante_sempre=("mandante_venceu", "mean"),
        acerto_elo=("acerto_elo", "mean"),
        brier_elo=("brier_elo", "mean"),
    )
    print(por_temporada.round(3).to_string())
    print(f"\nGeral: mandante sempre {jogos['mandante_venceu'].mean():.1%} | "
          f"Elo {jogos['acerto_elo'].mean():.1%} | Brier {jogos['brier_elo'].mean():.3f} (0,25 = chute 50%)")

    print("\nElo atual:")
    for time, nota in sorted(notas.items(), key=lambda t: -t[1]):
        print(f"  {time}  {nota:6.0f}")


def cmd_treinar(_args):
    partes = modelo.dividir(features.montar_tabela(dados.carregar_jogos()))
    treino, val = partes["treino"], partes["validacao"]
    print(f"treino {len(treino)} jogos | validação {len(val)} jogos (o teste fica guardado)\n")

    reg = modelo.treinar_logistica(treino)
    candidatos = {
        "mandante sempre": [treino["mandante_venceu"].mean()] * len(val),
        "Elo puro": val["prob_elo_m"],
        "logística": reg.predict_proba(val[features.COLUNAS_MODELO])[:, 1],
    }
    print(f"{'na validação':<16} {'acerto':>7} {'brier':>7} {'log_loss':>9}")
    for nome, prob in candidatos.items():
        m = modelo.avaliar(val["mandante_venceu"], prob)
        print(f"{nome:<16} {m['acerto']:>7.1%} {m['brier']:>7.3f} {m['log_loss']:>9.3f}")

    print("\nPesos da logística (features padronizadas: quanto maior, mais pesa):")
    for nome, peso in modelo.coeficientes(reg).items():
        print(f"  {nome:<14} {peso:+.3f}")


def cmd_ablation(_args):
    partes = modelo.dividir(features.montar_tabela(dados.carregar_jogos()))
    res = modelo.ablation(partes["treino"], partes["validacao"])
    base = res["todas as 8"]
    print(f"{'na validação':<36} {'acerto':>7} {'log_loss':>9} {'Δ log_loss':>11}")
    for nome, m in res.items():
        if nome == "só Elo":
            print()
        print(f"{nome:<36} {m['acerto']:>7.1%} {m['log_loss']:>9.4f} {m['log_loss'] - base['log_loss']:>+11.4f}")
    print("\nΔ positivo = piorou sem o grupo (ele ajudava). Perto de zero = não faz falta.")


def _imprimir_metricas(titulo, y, candidatos):
    print(f"{titulo:<22} {'acerto':>7} {'brier':>7} {'log_loss':>9}")
    for nome, prob in candidatos.items():
        m = modelo.avaliar(y, prob)
        print(f"{nome:<22} {m['acerto']:>7.1%} {m['brier']:>7.3f} {m['log_loss']:>9.4f}")


def _imprimir_erros(parte, prob):
    y = parte["mandante_venceu"]
    print("\nCalibração (quando o modelo diz X%, o favorito vence X% das vezes?):")
    print(f"  {'confiança':<10} {'jogos':>6} {'previsto':>9} {'real':>6}")
    for c in modelo.calibracao(y, prob):
        print(f"  {c['faixa']:<10} {c['jogos']:>6} {c['previsto']:>9.1%} {c['real']:>6.1%}")

    acertou = (prob > 0.5) == y.astype(bool)
    print("\nAcerto por mês da temporada:")
    for mes, a in acertou.groupby(parte["data"].dt.to_period("M")).agg(["mean", "size"]).iterrows():
        print(f"  {mes}  {a['mean']:.1%}  ({a['size']:.0f} jogos)")

    b2b = parte["b2b_m"] + parte["b2b_v"] > 0
    print(f"\nCom algum time em back-to-back: {acertou[b2b].mean():.1%} ({b2b.sum()} jogos) | "
          f"sem: {acertou[~b2b].mean():.1%} ({(~b2b).sum()} jogos)")


def cmd_comparar(_args):
    partes = modelo.dividir(features.montar_tabela(dados.carregar_jogos()))
    treino, val = partes["treino"], partes["validacao"]

    print("Grade do gradient boosting (5 melhores, ordenado por log loss na validação):")
    print(f"  {'features':>8} {'taxa':>5} {'prof':>4} {'árvores':>7} {'acerto':>7} {'log_loss':>9}")
    grade = modelo.grade_gbm(treino, val)
    for g in grade[:5]:
        print(f"  {g['features']:>8} {g['taxa']:>5} {g['profundidade']:>4} {g['arvores']:>7} {g['acerto']:>7.1%} {g['log_loss']:>9.4f}")

    melhor = grade[0]
    colunas_gbm = features.COLUNAS_MODELO if melhor["features"] == "4" else features.COLUNAS_CANDIDATAS
    gbm = modelo.treinar_gbm(treino, colunas_gbm, melhor["taxa"], melhor["profundidade"])
    reg = modelo.treinar_logistica(treino)
    prob_reg = reg.predict_proba(val[features.COLUNAS_MODELO])[:, 1]
    print()
    _imprimir_metricas("na validação 2024-25", val["mandante_venceu"], {
        "mandante sempre": [treino["mandante_venceu"].mean()] * len(val),
        "Elo puro": val["prob_elo_m"],
        "logística (4)": prob_reg,
        f"GBM ({melhor['features']})": gbm.predict_proba(val[colunas_gbm])[:, 1],
    })
    print("\nAnálise de erros da logística na validação:")
    _imprimir_erros(val, prob_reg)


def cmd_teste(_args):
    # Escolhas já feitas na validação (logística com 4 features). Aqui só se mede, nada se ajusta.
    # Treina com treino + validação: a validação já cumpriu o papel dela e são mais jogos para aprender.
    partes = modelo.dividir(features.montar_tabela(dados.carregar_jogos()))
    treino = pd.concat([partes["treino"], partes["validacao"]])
    teste = partes["teste"]
    reg = modelo.treinar_logistica(treino)
    gbm = modelo.treinar_gbm(treino)
    prob_reg = reg.predict_proba(teste[features.COLUNAS_MODELO])[:, 1]
    print(f"treino 2015-16 a 2024-25: {len(treino)} jogos | teste 2025-26: {len(teste)} jogos\n")
    _imprimir_metricas("no teste 2025-26", teste["mandante_venceu"], {
        "mandante sempre": [treino["mandante_venceu"].mean()] * len(teste),
        "Elo puro": teste["prob_elo_m"],
        "logística (escolhida)": prob_reg,
        "GBM (8)": gbm.predict_proba(teste[features.COLUNAS_CANDIDATAS])[:, 1],
    })
    _imprimir_erros(teste, prob_reg)


def cmd_grade_elo(_args):
    print("Log loss do Elo puro (menor é melhor):")
    print(f"{'mando':>6} {'K':>3} {'treino':>8} {'validação':>10}")
    for g in modelo.grade_elo(dados.carregar_jogos()):
        atual = "  <- atual" if (g["mando"], g["k"]) == (features.ELO_MANDO, features.ELO_K) else ""
        print(f"{g['mando']:>6} {g['k']:>3} {g['treino']:>8.4f} {g['validacao']:>10.4f}{atual}")


def _dia(texto):
    if texto in (None, "amanha", "amanhã"):
        return previsao.amanha()
    if texto == "hoje":
        return date.today()
    return date.fromisoformat(texto)


def cmd_prever(args):
    dia = _dia(args.data)
    dados.atualizar()
    prev = previsao.prever_dia(dia)
    if prev.empty:
        print(f"Nenhum jogo ainda não começado em {dia:%d/%m/%Y}.")
        return

    print(f"\nJogos de {dia:%d/%m/%Y}:")
    for p in prev.itertuples():
        cansado = [t for t, b in ((p.mandante, p.b2b_m), (p.visitante, p.b2b_v)) if b]
        nota = f"  (jogou ontem: {', '.join(cansado)})" if cansado else ""
        nota += "  (quadra neutra)" if p.neutro else ""
        pontos = max(1, round(abs(p.saldo_m)))
        print(f"  {p.visitante} @ {p.mandante}:  {p.favorito} {p.prob_favorito:.0%}, "
              f"por ~{pontos} ponto{'s' if pontos > 1 else ''}{nota}")
        print(f"      por quê: {p.motivo}")

    print(f"\nVitórias esperadas dos favoritos: {prev['prob_favorito'].sum():.1f} de {len(prev)}")
    print(f"Chance de TODOS os favoritos vencerem: {previsao.todos_favoritos(prev):.1%}")
    previsao.salvar(prev)
    print(f"Previsão guardada em {previsao.CSV_PREVISOES.relative_to(dados.RAIZ)}")


def cmd_conferir(args):
    if not args.sem_atualizar:
        dados.atualizar()
    jogo, total = previsao.carregar_conferencia()
    if jogo.empty:
        print("Nenhuma previsão com resultado ainda.")
        return

    for dia, grupo in jogo.groupby("data_jogo"):
        print(f"\n{dia}:")
        for p in grupo.itertuples():
            marca = "acertou" if p.acertou else "ZEBRA  " if p.prob_favorito >= 0.65 else "errou  "
            print(f"  {marca}  {p.visitante} @ {p.mandante}:  favorito {p.favorito} {p.prob_favorito:.0%}, venceu {p.vencedor}")

    m = modelo.avaliar(jogo["mandante_venceu"], jogo["prob_m"])
    print(f"\n{len(jogo)} jogos conferidos ({total - len(jogo)} aguardando resultado)")
    print(f"Acerto {m['acerto']:.1%} | Brier {m['brier']:.3f} | log loss {m['log_loss']:.3f}")
    print(f"Favoritos: esperado {jogo['prob_favorito'].sum():.1f} vitórias, vieram {jogo['acertou'].sum()}")
    print("Referência no teste 2025-26: acerto 68,5%, log loss 0,596. Com poucos jogos o número ainda balança muito.")


def cmd_saldo(_args):
    # Experimento: prever o saldo de pontos (regressão) em vez de só vence/perde, e converter em probabilidade.
    partes = modelo.dividir(features.montar_tabela(dados.carregar_jogos()))
    treino, val = partes["treino"], partes["validacao"]
    reg_saldo, sigma = modelo.treinar_saldo(treino)
    saldo_prev = reg_saldo.predict(val[features.COLUNAS_MODELO])
    erro_media = (val["saldo"] - treino["saldo"].mean()).abs().mean()
    erro_modelo = (val["saldo"] - saldo_prev).abs().mean()
    print("Erro médio absoluto do saldo na validação 2024-25:")
    print(f"  chutar a média do treino ({treino['saldo'].mean():+.1f}): {erro_media:.1f} pontos")
    print(f"  regressão linear:                 {erro_modelo:.1f} pontos")
    print(f"  sigma (desvio do erro no treino): {sigma:.1f} pontos -> P(vitória) = Phi(saldo / {sigma:.1f})\n")

    reg = modelo.treinar_logistica(treino)
    _imprimir_metricas("na validação 2024-25", val["mandante_venceu"], {
        "logística": reg.predict_proba(val[features.COLUNAS_MODELO])[:, 1],
        "saldo -> Phi(saldo/sigma)": modelo.prob_do_saldo(saldo_prev, sigma),
    })
    print("\nPesos da regressão (pontos de saldo por unidade de cada feature):")
    print(f"  {'intercepto':<14} {reg_saldo.intercept_:+.2f}  (mando de quadra entre times iguais)")
    for nome, peso in zip(features.COLUNAS_MODELO, reg_saldo.coef_):
        print(f"  {nome:<14} {peso:+.3f}")


def cmd_titulo(args):
    tabela, faltam = simulacao.chance_de_titulo(atualizar=not args.sem_atualizar, n=args.simulacoes)
    print(f"\n{args.simulacoes:,} simulações do resto da temporada ({faltam} jogos) + play-in + playoffs".replace(",", "."))
    print(f"\n  {'time':<5} {'conf':<6} {'campanha':>8} {'vitórias':>8} {'playoffs':>9} {'final conf':>10} {'final':>6} {'título':>7}")
    for t in tabela.head(args.top).itertuples():
        print(f"  {t.time:<5} {t.conferencia:<6} {t.campanha:>8} {t.vitorias_proj:>8.0f} {t.playoffs:>9.0%} "
              f"{t.final_conf:>10.0%} {t.final:>6.0%} {t.titulo:>7.1%}")
    print("\nVitórias = média projetada ao fim das 82 rodadas. Final conf = chegar à final da conferência.")
    print("O modelo não sabe de lesões e trocas; chances de título mudam bastante ao longo da temporada.")


def main():
    parser = argparse.ArgumentParser(prog="iknowball", description="Previsão de jogos da NBA")
    sub = parser.add_subparsers(required=True, metavar="comando")
    sub.add_parser("baixar", help="baixa os jogos da nba_api para data/jogos.csv").set_defaults(func=cmd_baixar)
    sub.add_parser("resumo", help="mostra os jogos por temporada e o mando de quadra").set_defaults(func=cmd_resumo)
    sub.add_parser("elo", help="calcula o Elo, mede o acerto por temporada e mostra o ranking atual").set_defaults(func=cmd_elo)
    sub.add_parser("treinar", help="treina a logística e compara com os baselines na validação").set_defaults(func=cmd_treinar)
    sub.add_parser("ablation", help="tira um grupo de features por vez e mede o impacto").set_defaults(func=cmd_ablation)
    sub.add_parser("comparar", help="logística x gradient boosting e análise de erros na validação").set_defaults(func=cmd_comparar)
    sub.add_parser("teste", help="nota final no teste 2025-26 (rodar uma vez, sem ajustar nada depois)").set_defaults(func=cmd_teste)
    sub.add_parser("grade-elo", help="testa combinações de mando e K do Elo").set_defaults(func=cmd_grade_elo)
    sub.add_parser("saldo", help="experimento: regressão do saldo de pontos x logística").set_defaults(func=cmd_saldo)
    p = sub.add_parser("prever", help="prevê os jogos de um dia (padrão: amanhã) e guarda a previsão")
    p.add_argument("--data", help="hoje, amanha ou AAAA-MM-DD")
    p.set_defaults(func=cmd_prever)
    c = sub.add_parser("conferir", help="compara as previsões guardadas com os resultados reais")
    c.add_argument("--sem-atualizar", action="store_true", help="não baixa os jogos de novo")
    c.set_defaults(func=cmd_conferir)
    t = sub.add_parser("titulo", help="simula o resto da temporada e os playoffs: chance de título de cada time")
    t.add_argument("--simulacoes", type=int, default=simulacao.SIMULACOES)
    t.add_argument("--top", type=int, default=16, help="quantos times mostrar")
    t.add_argument("--sem-atualizar", action="store_true", help="usa os CSVs salvos (offline)")
    t.set_defaults(func=cmd_titulo)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
