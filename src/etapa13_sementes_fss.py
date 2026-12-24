"""
etapa13_sementes_fss.py — ETAPA 13: BARRAS DE ERRO HONESTAS NA ESCALA DE TAMANHO FINITO
================================================================================================
Lenilson Torres Brito (UESPI)

Pergunta: a barra de erro de T*(L) que usamos na Seção 8 (bootstrap do conjunto de teste) mede TODA a
incerteza? Não: ela só mede o ruído das amostras de teste. Treinando a MESMA rede com 10 sementes
(etapa 9), T*(L) muda muito mais do que essa barra. Esta etapa:
  1. calcula T*(L) de cada rede (mlp2, mlp100, CNN) para cada semente e cada L;
  2. compara o espalhamento entre sementes com a barra de bootstrap;
  3. mede o LIMIAR EFETIVO m*_ef de cada rede treinada (o valor de |m| em que a saída cruza 1/2) e
     mostra que T*(L) da rede é, quase exatamente, o T*(L) do classificador-limiar ideal com esse m*
     (calculado com as séries de m da etapa 10, que são cadeias independentes);
  4. mostra como m*_ef muda com L, o que explica o sinal do erro de cada extrapolação de Tc.
NÃO treina nada e NÃO roda Monte Carlo: só lê dados/sementes/ (etapa 9) e dados/limiar/ (etapa 10).
Tempo: ~1 min.

Saídas:
  figuras/fig16_sementes_fss.(pdf|png)
  numeros_etapa13.tex (pasta config.TEX)
Uso:   python etapa13_sementes_fss.py
"""
import os
import numpy as np
import config as C
import dados as D
from estilo import plt, salvar, NumerosTex, rotulo, linha_tc, eixo_L, LARGURA, COR_L, COR_MODELO, MARCA_MODELO

REDES = ["mlp2", "mlp100", "cnn"]
ROT = {"mlp2": "mlp2", "mlp100": "mlp100", "cnn": "CNN"}
PASTA_S = f"{C.DATA}sementes/"
PASTA_M = f"{C.DATA}limiar/"


def m_series(L):
    """|m| das cadeias de Wolff da etapa 10, uma linha por temperatura de C.TEMPS_GRANDE."""
    return [np.abs(np.load(f"{PASTA_M}m_L{L}_T{T:.4f}.npy")) for T in C.TEMPS_GRANDE]


def Tstar_limiar(ms, mstar):
    """T*(L) do classificador-limiar ideal P = 1 se |m| > m*."""
    P = np.array([(a > mstar).mean() for a in ms])
    n = np.array([len(a) for a in ms])
    dP = np.sqrt(np.clip(P * (1 - P), 1.0 / n, None) / n)
    return D.cruzamento(C.TEMPS_GRANDE, P, dP, nboot=100)


def mstar_efetivo(m, p):
    """Valor de |m| em que a saída média da rede cruza 1/2. Usamos a regressão ISOTÔNICA (a melhor curva
    crescente que passa pelos pontos (|m|, p)), que não depende de escolher faixas de |m|."""
    from sklearn.isotonic import IsotonicRegression
    am = np.abs(m)
    f = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(am, p)
    g = np.linspace(am.min(), am.max(), 2001)
    y = f.predict(g)
    i = np.where(y >= 0.5)[0]
    if len(i) == 0 or i[0] == 0:
        return np.nan
    i = i[0]
    return g[i - 1] + (g[i] - g[i - 1]) * (0.5 - y[i - 1]) / max(y[i] - y[i - 1], 1e-12)


def sementes_de(nome):
    ss = sorted({int(f.split("_s")[-1][:-4]) for f in os.listdir(PASTA_S)
                 if f.startswith(nome + "_L") and f.endswith(".npz")})
    return [s for s in ss if all(os.path.exists(f"{PASTA_S}{nome}_L{L}_s{s}.npz") for L in C.LS)]


def calcular():
    ref = {L: D.conjuntos(L) for L in C.LS}
    MS = {L: m_series(L) for L in C.LS}
    R = {}
    for nome in REDES:
        ss = sementes_de(nome)
        Ts = np.full((len(ss), len(C.LS)), np.nan)
        dTs, mef, Tthr = Ts.copy(), Ts.copy(), Ts.copy()
        for i, s in enumerate(ss):
            for j, L in enumerate(C.LS):
                d = ref[L]
                p = np.load(f"{PASTA_S}{nome}_L{L}_s{s}.npz")["p"]
                P, dP = D.curva_P(d["T_te"], p)
                Ts[i, j], dTs[i, j] = D.cruzamento(C.TEMPS, P, dP)
                mef[i, j] = mstar_efetivo(d["m_te"], p)
                if np.isfinite(mef[i, j]):
                    Tthr[i, j] = Tstar_limiar(MS[L], mef[i, j])[0]
        Tc = np.array([D.ajuste_Tc(C.LS, Ts[i], dTs[i])[0] for i in range(len(ss))])
        R[nome] = dict(ss=ss, Ts=Ts, dTs=dTs, mef=mef, Tthr=Tthr, Tc=Tc)
        print(f"  {nome:7s} {len(ss)} sementes  Tc = {Tc.mean():.4f} ± {Tc.std(ddof=1):.4f}  "
              f"m*_ef(L=16..128) = " + " ".join(f"{v:.2f}" for v in np.nanmean(mef, axis=0)))
    curvas = {}
    for L in (32, 128):
        grade = np.linspace(0.25, 0.75, 41)
        curvas[L] = (grade, np.array([Tstar_limiar(MS[L], g)[0] for g in grade]))
    return R, curvas


def numeros(R):
    num = NumerosTex("etapa13")
    razoes, difs = [], []
    for nome, r in R.items():
        sd = np.nanstd(r["Ts"], axis=0, ddof=1)
        boot = np.nanmedian(r["dTs"], axis=0)
        razoes.append(sd / boot)
        difs.append((r["Ts"] - r["Tthr"]).ravel())
        tag = {"mlp2": "MlpDois", "mlp100": "MlpCem", "cnn": "CNN"}[nome]
        num[f"SfDispTsGrande{tag}"] = f"{sd[-1]:.3f}"                 # desvio entre sementes, L=128
        num[f"SfBootTsGrande{tag}"] = f"{boot[-1]:.4f}"              # barra de bootstrap típica, L=128
        num[f"SfRazao{tag}"] = f"{sd[-1] / boot[-1]:.0f}"
        n_ok = np.isfinite(r["Tc"]).sum()
        dp = r["Tc"].std(ddof=1)                                     # desvio padrão: incerteza de UMA rede
        epm = dp / np.sqrt(n_ok)                                     # erro padrão da média das n sementes
        num[f"SfNsigma{tag}"] = f"{abs(r['Tc'].mean() - C.TC) / dp:.1f}"     # em desvios padrão (o texto diz acima/abaixo)
        num[f"SfEpm{tag}"] = f"{epm:.4f}"                            # erro da média
        num[f"SfNepm{tag}"] = f"{abs(r['Tc'].mean() - C.TC) / epm:.1f}"      # em erros da média
        mm = np.nanmean(r["mef"], axis=0)
        num[f"SfMefPeq{tag}"] = f"{mm[0]:.2f}"                        # L = 16
        num[f"SfMefGrande{tag}"] = f"{mm[-1]:.2f}"                    # L = 128
        num[f"SfTcMin{tag}"] = f"{r['Tc'].min():.3f}"
        num[f"SfTcMax{tag}"] = f"{r['Tc'].max():.3f}"
    razoes = np.concatenate(razoes)
    difs = np.concatenate(difs)
    difs = difs[np.isfinite(difs)]
    num["SfRazaoMediana"] = f"{np.nanmedian(razoes):.0f}"              # mediana sobre redes e tamanhos
    num["SfDifMedia"] = f"{1e3 * np.mean(np.abs(difs)):.1f}"            # em unidades de 10^-3
    num["SfDifMax"] = f"{1e3 * np.max(np.abs(difs)):.0f}"
    num["SfNredes"] = str(sum(len(r["ss"]) for r in R.values()))
    # treinos da mlp2 que ficaram presos no platô (acurácia longe de Tc < 95%)
    presos = []
    for j, L in enumerate(C.LS):
        d = D.conjuntos(L)
        for s in R["mlp2"]["ss"]:
            p = np.load(f"{PASTA_S}mlp2_L{L}_s{s}.npz")["p"]
            al = D.acuracias(d["T_te"], d["y_te"], (p > 0.5).astype(int))[1]
            if al < 0.95:
                presos.append((L, s, al))
    num["SfPresosMlpDois"] = str(len(presos))
    for j, L in enumerate(C.LS):                                       # em que tamanhos: L = 16, 32, 64, 128 -> a, b, c, d
        num[f"SfPresosMlpDois{'abcd'[j]}"] = str(sum(1 for l, _, _ in presos if l == L))
    num["SfTreinosMlpDois"] = str(len(C.LS) * len(R["mlp2"]["ss"]))
    num["SfPresosAccMlpDois"] = f"{100 * np.mean([a for _, _, a in presos]):.0f}" if presos else "---"
    print("  mlp2 presa no platô em (L, semente, acurácia longe):", [(L, s, round(a, 2)) for L, s, a in presos])
    # mediana e média sem os treinos da mlp2 presos no platô
    num["SfDifMediana"] = f"{1e3 * np.median(np.abs(difs)):.1f}"
    dl = []
    for nome, r in R.items():
        d_ = r["Ts"] - r["Tthr"]
        if nome == "mlp2":
            for (L, s, _) in presos:
                d_[r["ss"].index(s), C.LS.index(L)] = np.nan
        dl.append(d_.ravel())
    dl = np.concatenate(dl)
    dl = dl[np.isfinite(dl)]
    num["SfDifMediaSemPresos"] = f"{1e3 * np.mean(np.abs(dl)):.1f}"
    num["SfDifMaxSemPresos"] = f"{1e3 * np.max(np.abs(dl)):.0f}"
    num["SfNpontos"] = str(len(difs))
    # quanto do espalhamento de T*(128) entre TODAS as redes treinadas o limiar efetivo explica
    a = np.concatenate([r["Ts"][:, -1] for r in R.values()])
    b = np.concatenate([r["Tthr"][:, -1] for r in R.values()])
    ok = np.isfinite(a) & np.isfinite(b)
    num["SfRdois"] = f"{np.corrcoef(a[ok], b[ok])[0, 1] ** 2:.2f}"
    num.gravar()
    print(f"  espalhamento entre sementes / bootstrap: mediana {np.nanmedian(razoes):.0f}x "
          f"(de {razoes.min():.1f}x a {razoes.max():.0f}x); "
          f"|T*_rede - T*_limiar| médio = {1e3 * np.mean(np.abs(difs)):.1f}e-3")


def figura(R, curvas):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(LARGURA, 2.75))
    x = 1.0 / np.array(C.LS, float)
    # (a) T*(L): cada semente é um ponto claro; ao lado, média e desvio padrão entre sementes
    linha_tc(a, C.TC, "y")
    xx = np.linspace(0, 0.066, 40)
    for k, nome in enumerate(REDES):
        r = R[nome]
        cor, marca, desl = COR_MODELO[nome], MARCA_MODELO[nome], (k - 1) * 0.0019
        for i in range(len(r["ss"])):
            a.plot(x + desl - 0.0005, r["Ts"][i], marca, ms=2.2, color=cor, alpha=0.4, mew=0)
        mu, sd = np.nanmean(r["Ts"], axis=0), np.nanstd(r["Ts"], axis=0, ddof=1)
        a.errorbar(x + desl + 0.0005, mu, sd, fmt=marca, ms=4, color=cor, capsize=1.5, lw=1, zorder=4)
        coef = np.polyfit(x, mu, 1, w=1 / sd)
        a.plot(xx, np.polyval(coef, xx), color=cor, lw=0.8)
    a.set_xlim(-0.002, 0.068); a.set_ylim(2.225, 2.47)
    a.set_xticks([0, 1 / 64, 1 / 32, 1 / 16]); a.set_xticklabels(["0", "1/64", "1/32", "1/16"])
    a.set_xlabel("$1/L$"); a.set_ylabel("$T^*(L)$")
    rotulo(a, "a", "dez sementes por rede")
    # (b) cada rede treinada cai sobre a curva do classificador-limiar ideal
    linha_tc(b, C.TC, "y")
    for L, (g, t) in curvas.items():
        b.plot(g, t, color=COR_L[L], lw=1.2)
    b.text(0.315, 2.425, "$L=32$", color=COR_L[32], fontsize=8.5, ha="left", va="center")
    b.text(0.25, 2.309, "$L=128$", color=COR_L[128], fontsize=8.5, ha="left", va="bottom")
    for nome in REDES:
        r = R[nome]
        for j, L in enumerate(C.LS):
            if L in curvas:
                b.plot(r["mef"][:, j], r["Ts"][:, j], MARCA_MODELO[nome], ms=3.6, color=COR_MODELO[nome],
                       mfc=COR_MODELO[nome] if L == 32 else "white", mew=0.9)
    b.set_xlabel("limiar efetivo $m^*_{\\rm ef}$ da rede"); b.set_ylabel("$T^*(L)$ da rede")
    rotulo(b, "b", "o limiar decide $T^*$")
    # (c) o limiar aprendido muda com L
    for k, nome in enumerate(REDES):
        r = R[nome]
        mu, sd = np.nanmean(r["mef"], axis=0), np.nanstd(r["mef"], axis=0, ddof=1)
        c.errorbar(np.array(C.LS) * (1 + 0.05 * (k - 1)), mu, sd, fmt=MARCA_MODELO[nome] + "-", ms=4, capsize=1.5,
                   color=COR_MODELO[nome], lw=1, label=ROT[nome])
    c.set_xscale("log", base=2); eixo_L(c, C.LS)
    c.set_xlabel("$L$"); c.set_ylabel("$m^*_{\\rm ef}$")
    rotulo(c, "c", "e o limiar muda com $L$")
    h, l = c.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=3)
    salvar(fig, "fig16_sementes_fss")


if __name__ == "__main__":
    R, curvas = calcular()
    numeros(R)
    figura(R, curvas)
