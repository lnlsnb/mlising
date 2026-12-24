"""
etapa8_binder_paisagem.py — duas réguas "de físico" para o que as redes fizeram
===============================================================================

(A) Cumulante de Binder  U_4 = 1 - <m^4> / (3 <m^2>^2)  calculado DIRETAMENTE das configurações
    salvas na etapa 1 (nenhum Monte Carlo novo). As curvas U_4(T) de tamanhos diferentes se
    cruzam perto de Tc porque U_4 é adimensional: o fator L^(beta/nu) se cancela na razão.
    É a régua "clássica" contra a qual comparamos o T*(L) dos classificadores.       -> fig04

(B) Paisagem de perda da mlp2. A mlp2 treinada tem pesos quase uniformes em cada neurônio
    (w_k . s ~ W_k m), vieses e pesos de saída quase iguais. Ela se reduz, portanto, a

        z(m) = v [ sig(W1 m + c) + sig(W2 m + c) ] + d ,     P = sig(z)

    com só DOIS parâmetros relevantes (W1, W2). Desenhamos a entropia cruzada L(W1, W2) e
    trajetórias do treino (otimizador Adam) partindo de neurônios quase iguais. A diagonal
    W1 = W2 é o "platô simétrico": a rede precisa QUEBRAR a simetria entre seus neurônios para
    representar |m|, uma imagem da quebra de simetria Z2 do próprio ferromagneto.  -> fig10

Uso:  python etapa8_binder_paisagem.py
"""
import numpy as np
import torch
import config as C
import dados as D
from estilo import plt, salvar, rotulo, linha_tc, NumerosTex, LARGURA, COR_L, MARCA_L, INK, INK2, com_erro

U_ESTRELA = 0.61069          # U_4 em Tc, L -> infinito (Kamieniarz & Blöte 1993)
NBOOT = 300
rng = np.random.default_rng(C.SEMENTE_BASE)


# ---------------------------------------------------------------------------- (A) Binder
def binder(m):
    m2, m4 = np.mean(m ** 2), np.mean(m ** 4)
    return 1.0 - m4 / (3.0 * m2 ** 2)


def curva_binder(L):
    d = D.carregar(L)
    T, m = d["T"], d["m"]
    U, dU = [], []
    for t in C.TEMPS:
        mt = m[T == t]                                  # as duas cadeias juntas
        U.append(binder(mt))
        bs = [binder(mt[rng.integers(0, len(mt), len(mt))]) for _ in range(NBOOT)]
        dU.append(np.std(bs))
    return np.array(U), np.array(dU), d


def cruz(Ts, U1, U2):
    """Primeiro T em que U_L - U_2L troca de sinal (interpolação linear). Devolve (T_x, U_x)."""
    g = U1 - U2
    for i in range(len(Ts) - 1):
        if 1.9 < Ts[i] < 2.7 and g[i] * g[i + 1] < 0:
            f = g[i] / (g[i] - g[i + 1])
            return Ts[i] + f * (Ts[i + 1] - Ts[i]), U1[i] + f * (U1[i + 1] - U1[i])
    return np.nan, np.nan


def parte_A(n):
    Ts = C.TEMPS
    curvas = {L: curva_binder(L) for L in C.LS}
    pares, Tx, dTx, Ux = [], [], [], []
    for La, Lb in zip(C.LS[:-1], C.LS[1:]):
        (Ua, dUa, _), (Ub, dUb, _) = curvas[La], curvas[Lb]
        t0, u0 = cruz(Ts, Ua, Ub)
        bs = [cruz(Ts, Ua + dUa * rng.standard_normal(len(Ts)),
                   Ub + dUb * rng.standard_normal(len(Ts)))[0] for _ in range(NBOOT)]
        pares.append((La, Lb)); Tx.append(t0); dTx.append(np.nanstd(bs)); Ux.append(u0)

    # listras topológicas: configurações de BAIXA temperatura com |m| pequeno (fases "enroladas" no toro)
    dL = curvas[max(C.LS)][2]
    baixa = dL["T"] <= 1.8
    n["FracListras"] = f"{100 * np.mean(np.abs(dL['m'][baixa]) < 0.5):.1f}"

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(LARGURA, 2.35))
    for ax in (a, b):
        linha_tc(ax, C.TC); ax.axhline(U_ESTRELA, color=INK2, ls=":", lw=0.9)
        for L in C.LS:
            U, dU, _ = curvas[L]
            ax.errorbar(Ts, U, dU, fmt=MARCA_L[L] + "-", ms=2.6 if ax is a else 3.4, lw=0.9, color=COR_L[L], label=f"$L={L}$")
        ax.set_xlabel("$T$"); ax.set_ylabel("$U_4$")
    a.set_ylim(-0.03, 0.72); a.set_xticks([1, 2, 3])
    a.text(3.6, U_ESTRELA + 0.012, r"$U^*=0.6107$", color=INK2, fontsize=7.8, ha="right", va="bottom")
    a.legend(loc="lower left")
    rotulo(a, "a", "cumulante de Binder")
    b.set_xlim(2.19, 2.36); b.set_ylim(0.50, 0.665); b.set_xticks([2.2, 2.25, 2.3, 2.35])
    rotulo(b, "b", "a região do cruzamento")
    x = [1.0 / Lb for _, Lb in pares]
    linha_tc(c, C.TC, "y")
    for (_, Lb), xi, ti, di in zip(pares, x, Tx, dTx):              # a cor e o símbolo do maior L de cada par
        c.errorbar(xi, ti, di, fmt=MARCA_L[Lb], color=COR_L[Lb], ms=5, lw=1.3, capsize=2)
    c.text(0.0005, C.TC + 0.0005, "$T_c$ exato", fontsize=7.8, ha="left", va="bottom")
    for (La, Lb), xi, ti in zip(pares, x, Tx):
        c.annotate(f"${La}\\times{Lb}$", (xi, ti), textcoords="offset points", xytext=(5, -9), fontsize=7.8, color=INK2)
    c.set_xlim(0, 0.041); c.set_xticks([0, 1 / 128, 1 / 64, 1 / 32]); c.set_xticklabels(["0", "1/128", "1/64", "1/32"])
    c.set_xlabel("$1/(2L)$"); c.set_ylabel(r"$T$ do cruzamento")
    rotulo(c, "c", r"cruzamento de cada par $L\times2L$")
    salvar(fig, "fig04_binder")

    for (La, Lb), t, dt, u in zip(pares, Tx, dTx, Ux):
        tag = "abc"[C.LS.index(La)]
        n["TBinder" + tag] = com_erro(t, dt)
        n["UBinder" + tag] = f"{u:.3f}"
        n["DesvTBinder" + tag] = f"{100 * abs(t - C.TC) / C.TC:.2f}"     # desvio de cada par
    k = int(np.nanargmin(dTx[-1:])) if False else len(Tx) - 1
    n["DesvTBinder"] = f"{100 * abs(Tx[k] - C.TC) / C.TC:.2f}"
    return pares, Tx, dTx, Ux


# ---------------------------------------------------------------------------- (B) paisagem
def parte_B(n):
    salvo = torch.load(C.DATA + "modelos_L32.pt", weights_only=False)
    est, hist = salvo["mlp2"]
    W = est["oculta.weight"].sum(1).numpy()
    c = float(est["oculta.bias"].mean()); v = float(est["saida.weight"].mean()); dd = float(est["saida.bias"])
    n["WUmReal"], n["WDoisReal"] = f"{W[0]:.1f}", f"{W[1]:.1f}"

    dset = D.conjuntos(32)
    m = np.concatenate([dset["m_tr"], -dset["m_tr"]])          # aumento s -> -s (m -> -m)
    y = np.concatenate([dset["y_tr"], dset["y_tr"]]).astype(np.float64)
    # a perda só depende da distribuição de (m, y): histograma ponderado (200 bins) = mesma soma, ~40x mais rápido
    bordas = np.linspace(-1, 1, 201); cent = 0.5 * (bordas[1:] + bordas[:-1])
    h1, _ = np.histogram(m[y == 1], bordas); h0, _ = np.histogram(m[y == 0], bordas)
    mt = torch.tensor(np.concatenate([cent, cent]))
    yt = torch.tensor(np.concatenate([np.ones(200), np.zeros(200)]))
    wt = torch.tensor(np.concatenate([h1, h0]) / len(m))
    ok = wt > 0
    mt, yt, wt = mt[ok], yt[ok], wt[ok]
    _b = torch.nn.functional.binary_cross_entropy_with_logits
    bce = lambda z, yy, reduction="mean": ((_b(z, yy.expand_as(z), reduction="none") * wt).sum(-1)
                                          if reduction == "none" else (_b(z, yy, reduction="none") * wt).sum())

    def perda(W1, W2, cc=c, vv=v, d0=dd):
        z = vv * (torch.sigmoid(W1 * mt + cc) + torch.sigmoid(W2 * mt + cc)) + d0
        return bce(z, yt)

    # paisagem PERFILADA: para cada (W1, W2) minimizamos L sobre (c, v, d) — vetorizado na grade
    g = np.linspace(-30, 30, 61)
    A, B = np.meshgrid(g, g)
    W1g, W2g = torch.tensor(A)[..., None], torch.tensor(B)[..., None]
    cvd = torch.zeros(3, *A.shape, 1, dtype=torch.float64)
    cvd[0] -= 5.0; cvd[1] += 5.0
    cvd.requires_grad_(True)
    opt = torch.optim.Adam([cvd], lr=0.1)
    for it in range(1500):
        opt.zero_grad()
        z = cvd[1] * (torch.sigmoid(W1g * mt + cvd[0]) + torch.sigmoid(W2g * mt + cvd[0])) + cvd[2]
        lg = bce(z, yt, reduction="none")
        lg.sum().backward(); opt.step()
    Lmap = lg.detach().numpy()
    n["PerdaMinPais"] = f"{Lmap.min():.3f}"
    n["PerdaDiagPais"] = f"{np.diag(Lmap).min():.3f}"

    # descida do gradiente no modelo reduzido COMPLETO (W1, W2, c, v, d). Começamos com os dois
    # neurônios IGUAIS a menos de uma assimetria eps: o estado simétrico é um ponto de sela.
    EPS = [0.0, 1e-4, 1e-2, 1.0]
    trajs, curvas, plato = [], [], []
    for eps in EPS:
        p = torch.tensor([0.5, 0.5 + eps, 0.0, 0.5, 0.0], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([p], lr=0.02)
        cam, lc = [], []
        for it in range(8000):
            opt.zero_grad()
            l = perda(p[0], p[1], p[2], p[3], p[4]); l.backward(); opt.step()
            cam.append(p[:2].detach().numpy().copy()); lc.append(l.item())
        lc = np.array(lc)
        trajs.append(np.array(cam)); curvas.append(lc)
        plato.append(lc[-1])
    for tag, x in zip("ABCD", plato):
        n["PerdaFinal" + tag] = f"{x:.3f}"            # A: eps=0, B: 1e-4, C: 1e-2, D: 1
    n["PerdaSimetrica"] = f"{curvas[0][-1]:.3f}"
    # uma cor e um traço por diferença inicial; as duas menores (0 e 1e-4) ficam presas, as outras duas escapam
    cor = [INK, "#ff8a00", "#ec1e6c", "#1a5cf0"]
    traco = [":", "-", "-", "-"]
    fig = plt.figure(figsize=(LARGURA, 2.55))
    e1, e2, e3 = fig.subfigures(1, 3, width_ratios=[1.0, 1.18, 1.0])
    mapa = "YlGnBu"
    a3 = e1.add_axes([0.08, -0.02, 0.96, 1.0], projection="3d")
    A, B = np.meshgrid(g, g)
    a3.computed_zorder = False                                 # a trajetória fica visível sobre a superfície
    a3.plot_surface(A, B, Lmap, cmap=mapa, lw=0, antialiased=True, alpha=0.95, rstride=1, cstride=1, rasterized=True)
    t, lt = trajs[2], curvas[2]
    a3.plot(t[:, 0], t[:, 1], np.array(lt) + 0.03, color=cor[2], lw=2, zorder=10)
    a3.set_xlabel("$W_1$", labelpad=-8); a3.set_ylabel("$W_2$", labelpad=-8); a3.set_zlabel("")
    e1.text(0.02, 0.76, "perda", fontsize=8.5)
    a3.set_xticks([-20, 0, 20]); a3.set_yticks([-20, 0, 20]); a3.set_zticks([0, 0.3, 0.6]); a3.tick_params(pad=-3, labelsize=7)
    a3.view_init(36, -125); a3.set_box_aspect((1, 1, 0.72), zoom=1.0)
    e1.text(0.03, 0.965, r"$\mathbf{(a)}$ paisagem de perda", fontsize=8.8, va="center")

    a2 = e2.subplots()
    cs = a2.contourf(g, g, Lmap, levels=np.linspace(0, 0.7, 29), cmap=mapa)
    cs.set_rasterized(True)
    a2.plot(g, g, color=INK, ls="--", lw=0.7)
    for k, t in enumerate(trajs):
        a2.plot(t[:, 0], t[:, 1], color=cor[k], lw=1.7, ls=traco[k], zorder=5 + k)
        a2.plot(*t[-1], "*", color=cor[k], ms=9, mec="white", mew=0.6, zorder=12)
    a2.plot(*trajs[0][0], "o", color="white", ms=4.5, mec=INK, mew=0.7, zorder=13)
    a2.text(-17, -24, "$W_1=W_2$", color="white", fontsize=7.8, ha="left", va="center")
    a2.set_xlabel(r"$W_1=\sum_i w_{1i}$"); a2.set_ylabel(r"$W_2=\sum_i w_{2i}$"); a2.set_aspect("equal"); a2.grid(False)
    a2.set_xticks([-20, 0, 20]); a2.set_yticks([-20, 0, 20])
    cb = e2.colorbar(cs, cax=a2.inset_axes([1.04, 0, 0.05, 1]), ticks=[0, 0.2, 0.4, 0.6]); cb.set_label("perda")
    cb.outline.set_visible(False)
    rotulo(a2, "b", "trajetórias do treino")

    a1 = e3.subplots()
    a1.axhline(np.log(2), color=INK2, ls=":", lw=0.9)
    nomes = [r"$\varepsilon=0$", r"$\varepsilon=10^{-4}$", r"$\varepsilon=10^{-2}$", r"$\varepsilon=1$"]
    for k, lc in enumerate(curvas):
        a1.plot(1 + np.arange(len(lc)), lc, color=cor[k], lw=2.4 if k == 1 else 1.3, ls=":" if k == 0 else "-",
                zorder=6 if k == 0 else 4, label=nomes[k])
    a1.text(1.2, np.log(2) + 0.012, r"$\ln2$ (saída sempre 1/2)", fontsize=7.8, color=INK2, va="bottom")
    a1.text(8e3, 0.505, "reconhece\num só estado", fontsize=7.8, ha="right", va="bottom", linespacing=1.1)
    a1.text(8e3, 0.035, "reconhece\nos dois", fontsize=7.8, ha="right", va="bottom", linespacing=1.1)
    a1.set_xscale("log"); a1.set_xlim(1, 1e4); a1.set_ylim(-0.02, 0.78)
    a1.set_xlabel("iteração (Adam)"); a1.set_ylabel(r"perda $\mathcal{L}$")
    a1.legend(loc="lower left", bbox_to_anchor=(0.0, 0.12))
    rotulo(a1, "c", "presa ou livre do platô")
    salvar(fig, "fig10_paisagem")


if __name__ == "__main__":
    n = NumerosTex("etapa8")
    parte_A(n)
    if "--so-binder" not in __import__("sys").argv:
        parte_B(n)
    n.gravar()
