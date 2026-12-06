"""Divisão temporal, treino e avaliação dos modelos."""
import numpy as np
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from iknowball.features import COLUNAS_CANDIDATAS, COLUNAS_MODELO, calcular_elo

SEMENTE = 42

# Por tempo, nunca sorteado: na vida real o passado prevê o futuro.
TREINO = [f"{a}-{str(a + 1)[-2:]}" for a in range(2015, 2024)]  # 2015-16 a 2023-24 (2014-15 é aquecimento do Elo)
VALIDACAO = ["2024-25"]  # escolher parâmetros
TESTE = ["2025-26"]  # usar UMA vez, no final
AO_VIVO = ["2026-27"]  # a demo


def dividir(tab):
    return {nome: tab[tab["temporada"].isin(temps)]
            for nome, temps in (("treino", TREINO), ("validacao", VALIDACAO), ("teste", TESTE), ("ao_vivo", AO_VIVO))}


def treinar_logistica(treino, colunas=COLUNAS_MODELO):
    # Padronizar (média 0, desvio 1) deixa os coeficientes comparáveis entre si. O scaler aprende só com o treino.
    modelo = make_pipeline(StandardScaler(), LogisticRegression(random_state=SEMENTE))
    modelo.fit(treino[colunas], treino["mandante_venceu"])
    return modelo


def treinar_gbm(treino, colunas=COLUNAS_CANDIDATAS, taxa=0.1, profundidade=2):
    # Árvores não precisam de padronização e lidam bem com features redundantes, por isso recebe as 8.
    # early_stopping separa 10% do treino e para de criar árvores quando esse pedaço para de melhorar.
    modelo = HistGradientBoostingClassifier(learning_rate=taxa, max_depth=profundidade, max_iter=500,
                                            early_stopping=True, random_state=SEMENTE)
    modelo.fit(treino[colunas], treino["mandante_venceu"])
    return modelo


def grade_gbm(treino, val, taxas=(0.02, 0.05, 0.1), profundidades=(2, 3, 5)):
    """Testa combinações de hiperparâmetros do GBM, com 4 e com 8 features, medindo na validação."""
    linhas = []
    for nome, colunas in (("4", COLUNAS_MODELO), ("8", COLUNAS_CANDIDATAS)):
        for taxa in taxas:
            for prof in profundidades:
                gbm = treinar_gbm(treino, colunas, taxa, prof)
                m = avaliar(val["mandante_venceu"], gbm.predict_proba(val[colunas])[:, 1])
                linhas.append({"features": nome, "taxa": taxa, "profundidade": prof, "arvores": gbm.n_iter_, **m})
    return sorted(linhas, key=lambda l: l["log_loss"])


def calibracao(y, prob, faixas=(0.5, 0.6, 0.7, 0.8, 1.0)):
    """Agrupa pela confiança no favorito e compara a chance prevista com a frequência real de vitória."""
    prob = np.asarray(prob)
    fav = np.maximum(prob, 1 - prob)
    acertou = (prob > 0.5) == np.asarray(y).astype(bool)
    linhas = []
    for ini, fim in zip(faixas, faixas[1:]):
        sel = (fav >= ini) & (fav < fim) if fim < 1 else fav >= ini
        linhas.append({"faixa": f"{ini:.0%}-{fim:.0%}", "jogos": int(sel.sum()),
                       "previsto": fav[sel].mean(), "real": acertou[sel].mean()})
    return linhas


GRUPOS = {
    "forma (saldo10)": ["dif_saldo10"],
    "eficiência (ataque/defesa10)": ["dif_ataque10", "dif_defesa10"],
    "descanso (dias)": ["descanso_m", "descanso_v"],
    "back-to-back": ["b2b_m", "b2b_v"],
}
EXPERIMENTOS = {
    "só Elo": ["dif_elo"],
    "Elo + back-to-back": ["dif_elo", "b2b_m", "b2b_v"],
    "FINAL: Elo + back-to-back + forma": COLUNAS_MODELO,
    "+ eficiência": COLUNAS_MODELO + ["dif_ataque10", "dif_defesa10"],
    "+ descanso": COLUNAS_MODELO + ["descanso_m", "descanso_v"],
}


def ablation(treino, val):
    """Tira um grupo de features por vez, retreina e mede na validação. Piorou muito = o grupo importava."""
    def medir(colunas):
        reg = treinar_logistica(treino, colunas)
        return avaliar(val["mandante_venceu"], reg.predict_proba(val[colunas])[:, 1])

    resultados = {"todas as 8": medir(COLUNAS_CANDIDATAS)}
    for nome, cols in GRUPOS.items():
        resultados[f"8 sem {nome}"] = medir([c for c in COLUNAS_CANDIDATAS if c not in cols])
    resultados.update({nome: medir(cols) for nome, cols in EXPERIMENTOS.items()})
    return resultados


def grade_elo(jogos, mandos=(0, 25, 50, 75, 100), ks=(15, 20, 25)):
    """Mede o Elo puro (sem logística) para cada combinação de mando e K, no treino e na validação."""
    linhas = []
    for mando in mandos:
        for k in ks:
            elo, _ = calcular_elo(jogos, k, mando)
            tab = jogos.join(elo)
            linha = {"mando": mando, "k": k}
            for nome, temps in (("treino", TREINO), ("validacao", VALIDACAO)):
                parte = tab[tab["temporada"].isin(temps)]
                linha[nome] = avaliar(parte["mandante_venceu"], parte["prob_elo_m"])["log_loss"]
            linhas.append(linha)
    return linhas


def avaliar(y, prob):
    prob = np.asarray(prob)
    return {
        "acerto": accuracy_score(y, prob > 0.5),
        "brier": brier_score_loss(y, prob),  # 0,25 = chutar 50% em tudo; menor é melhor
        "log_loss": log_loss(y, prob, labels=[0, 1]),  # pune caro a confiança errada
    }


def coeficientes(modelo):
    reg = modelo[-1]
    return dict(intercepto=reg.intercept_[0], **dict(zip(modelo.feature_names_in_, reg.coef_[0])))


def pesos_brutos(modelo):
    """Desfaz a padronização: z = base + soma(peso * valor). base = jogo neutro (Elo igual, ninguém cansado, mesma forma)."""
    scaler, reg = modelo[0], modelo[-1]
    pesos = reg.coef_[0] / scaler.scale_
    base = reg.intercept_[0] - (pesos * scaler.mean_).sum()
    return base, dict(zip(modelo.feature_names_in_, pesos))


def treinar_saldo(treino, colunas=COLUNAS_MODELO):
    """Regressão linear do saldo (pontos do mandante - visitante) com as mesmas features da logística.
    sigma = desvio do erro no treino: liga saldo e probabilidade por P(vitória) = Phi(saldo / sigma)."""
    reg = LinearRegression().fit(treino[colunas], treino["saldo"])
    sigma = (treino["saldo"] - reg.predict(treino[colunas])).std()
    return reg, sigma


def prob_do_saldo(saldo, sigma):
    return ndtr(np.asarray(saldo) / sigma)  # ndtr = Phi, a acumulada da normal
