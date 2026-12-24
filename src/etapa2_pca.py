"""
etapa2_pca.py — ETAPA 2: aprendizado NÃO supervisionado (PCA) e o que ele "descobre"
=====================================================================================

A análise de componentes principais (PCA) recebe as configurações SEM rótulos e procura as
direções de maior variância no espaço de dimensão N = L^2. Três fatos, verificados aqui:

 (1) O 1o componente é (quase) o vetor uniforme u = (1,...,1)/sqrt(N): projetar nele dá
     p1 = u.s = sqrt(N) m. A PCA "encontra" a MAGNETIZAÇÃO, o parâmetro de ordem (Wang, 2016).
 (2) Por quê? Os dados são invariantes por translação (contorno periódico): a matriz de covariância
     C_ij = <s_i s_j> - <s_i><s_j> depende só de r_i - r_j. Matrizes assim são diagonalizadas por
     ondas planas: os autovetores da PCA são modos de Fourier e os AUTOVALORES são o FATOR DE ESTRUTURA
         lambda(k) = S(k) = < |sum_r s_r e^{-i k.r}|^2 > / N
     (média sobre todo o conjunto de dados). O modo k = 0 é a magnetização; os seguintes vêm em
     grupos de 4 degenerados (k = (2pi/L,0), (0,2pi/L) e seus opostos; cos e sen): simetria da rede.
 (3) O maior autovalor é lambda_1 = S(0) = N <m^2> (média sobre as temperaturas) = <T chi'>_T:
     a variância que a PCA "explica" é uma suscetibilidade.

Figuras: fig05_pca_estrutura (L=32), fig06_pca_fases
Uso:     python etapa2_pca.py        (~1 min)
"""
import numpy as np
from sklearn.decomposition import PCA
import config as C
from estilo import (plt, salvar, rotulo, linha_tc, sem_eixos, NumerosTex, LARGURA, COR_L, MARCA_L, COR_M,
                    CMAP_T, CMAP_PESO, norma_T, cor_T, INK, INK2)

num = NumerosTex("etapa2")
L0 = 32


def carregar(L, cadeia=0):
    d = np.load(C.arquivo_dados(L))
    sel = d["cadeia"] == cadeia
    return d["S"][sel].reshape(sel.sum(), -1).astype(np.float32), d["T"][sel], d["m"][sel]


def fator_estrutura(S2d):
    """S(k) = <|FFT(s)|^2>/N para todos os k da rede (média sobre as configurações)."""
    n, L, _ = S2d.shape
    F = np.fft.fft2(S2d.astype(np.float64))
    return (np.abs(F) ** 2).mean(axis=0) / (L * L)


def ajustar(L, ncomp=13):
    X, T, m = carregar(L)
    # para L <= 32 diagonalizamos EXATAMENTE a matriz de covariância (N x N, N <= 1024);
    # para L maiores só usamos o maior autovalor, que o método aleatorizado obtém com precisão.
    if L <= 32:
        pca = PCA(n_components=ncomp, svd_solver="covariance_eigh").fit(X)
    else:
        pca = PCA(n_components=ncomp, svd_solver="randomized", random_state=C.SEMENTE_ML).fit(X)
    return pca, X, T, m


def fig_estrutura():
    pca, X, T, m = ajustar(L0)
    N = L0 * L0
    lam, frac = pca.explained_variance_, 100 * pca.explained_variance_ratio_
    # grupos de modos com o mesmo |k|: a mesma cor em (a) e em (e)
    grupos = [(slice(0, 1), COR_M, r"$\mathbf{k}=0$, a magnetização"),
              (slice(1, 5), "#c2185b", r"$|\mathbf{k}|=2\pi/L$"),
              (slice(5, 9), "#00897b", r"$\sqrt{2}\,(2\pi/L)$"),
              (slice(9, 13), "#4a4fd0", r"$4\pi/L$")]
    fig = plt.figure(figsize=(LARGURA, 4.0))
    ax = fig.subplot_mosaic("aabc;deff", height_ratios=[1, 1.12])
    a = ax["a"]
    n = np.arange(1, len(lam) + 1)
    # barras em escala linear, a partir do zero: o primeiro componente domina. A ampliação mostra os outros doze,
    # que vêm em grupos de quatro barras iguais
    zoom = a.inset_axes([0.27, 0.24, 0.72, 0.57])
    for s, cor, nome in grupos:
        a.bar(n[s], frac[s], width=0.78, color=cor)
        if s.start > 0:
            zoom.bar(n[s], frac[s], width=0.78, color=cor)
            zoom.text(n[s].mean(), frac[s].max() + 0.06, nome, ha="center", va="bottom", fontsize=7.8)
    a.set_ylim(0, 50); a.set_yticks([0, 20, 40]); a.set_xlim(0.3, 13.7); a.set_xticks([1, 3, 5, 7, 9, 11, 13]); a.grid(axis="x", visible=False)
    a.text(0.62, frac[0] + 1, rf"{frac[0]:.0f}%: {grupos[0][2]}", ha="left", va="bottom", fontsize=7.8)
    a.set_xlabel("componente principal"); a.set_ylabel("variância explicada (%)")
    zoom.set_ylim(0, 1.5); zoom.set_yticks([0, 0.5, 1.0]); zoom.set_xlim(1.4, 13.6); zoom.set_xticks([2, 5, 6, 9, 10, 13])
    zoom.grid(axis="x", visible=False); zoom.tick_params(labelsize=7.2)
    rotulo(a, "a", f"espectro da PCA, $L={L0}$")
    v1 = pca.components_[0].reshape(L0, L0) * np.sqrt(N)
    v2 = pca.components_[1].reshape(L0, L0) * np.sqrt(N)
    v1 = v1 * np.sign(v1.mean())                                  # o sinal de um autovetor é arbitrário
    for letra, v, nome in [("b", v1, "1º componente"), ("c", v2, "2º componente")]:
        im = ax[letra].imshow(v, cmap=CMAP_PESO, vmin=-1.6, vmax=1.6)
        sem_eixos(ax[letra]); rotulo(ax[letra], letra, nome)
    cb = fig.colorbar(im, ax=[ax["b"], ax["c"]], location="right", shrink=0.9, aspect=18, pad=0.02)
    cb.set_label(r"peso $\times\sqrt{N}$"); cb.outline.set_visible(False)
    d = ax["d"]
    p1 = pca.transform(X)[:, 0]
    sgn = np.sign(np.corrcoef(p1, m)[0, 1])
    sc = d.scatter(np.sqrt(N) * m, sgn * p1, c=T, s=2, cmap=CMAP_T, norm=norma_T(C.TC), rasterized=True, linewidths=0)
    lim = np.sqrt(N) * 1.08
    d.plot([-lim, lim], [-lim, lim], color=INK, lw=0.7, ls=":")
    d.set_xlabel(r"$\sqrt{N}\,m$"); d.set_ylabel("projeção $p_1$"); d.set_xticks([-30, 0, 30]); d.set_yticks([-30, 0, 30])
    rotulo(d, "d", r"$p_1=\sqrt{N}\,m$")
    e = ax["e"]
    Sk = fator_estrutura(X.reshape(-1, L0, L0))
    Sk_ord = np.sort(Sk.ravel())[::-1][:len(lam)]
    xx = np.array([Sk_ord.min() * 0.5, Sk_ord.max() * 2])
    e.plot(xx, xx, color=INK, ls=":", lw=0.7)
    for s, cor, _ in grupos:
        e.plot(Sk_ord[s], lam[s], "o", color=cor, ms=4.5, mec="white", mew=0.4)
    e.set_xscale("log"); e.set_yscale("log")
    e.set_xlabel(r"$S(\mathbf{k})$ por FFT"); e.set_ylabel(r"autovalor $\lambda$")
    rotulo(e, "e", r"$\lambda=S(\mathbf{k})$")
    # (f) um histograma por temperatura, cada um na sua linha e com a sua altura máxima igual a 1
    g = ax["f"]
    alvo = [1.5, 2.1, C.TC, 2.45, 3.0]
    for k, Tm in enumerate(alvo):
        Ts = C.TEMPS[np.argmin(np.abs(C.TEMPS - Tm))]
        h, b = np.histogram(sgn * p1[T == Ts] / np.sqrt(N), bins=45, range=(-1.05, 1.05))
        y0 = len(alvo) - 1 - k
        g.stairs(y0 + 0.86 * h / h.max(), b, baseline=y0, fill=True, color=cor_T(Ts, C.TC))
        g.text(1.12, y0 + 0.12, f"$T={Ts:.3f}$", fontsize=7.8, va="bottom", ha="left")
        g.axhline(y0, color=INK2, lw=0.5)
    g.set_xlim(-1.08, 1.55); g.set_ylim(0, len(alvo)); g.set_yticks([]); g.grid(False); g.spines["left"].set_visible(False)
    g.set_xticks([-1, -0.5, 0, 0.5, 1]); g.set_xlabel(r"$p_1/\sqrt{N}=m$")
    rotulo(g, "f", r"distribuição de $p_1/\sqrt{N}$ em cinco temperaturas")
    salvar(fig, "fig05_pca_estrutura")
    rel = np.abs(lam - Sk_ord) / Sk_ord
    num["ErroSk"] = f"{100 * rel.max():.1f}"
    num["ErroSkMedio"] = f"{100 * rel.mean():.1f}"                 # erro médio, além do máximo
    num["VarUm"] = f"{100 * pca.explained_variance_ratio_[0]:.1f}"
    num["VarDois"] = f"{100 * pca.explained_variance_ratio_[1]:.2f}"
    num["CorrPm"] = f"{abs(np.corrcoef(p1, m)[0, 1]):.5f}"
    num["DesvUni"] = f"{np.std(v1):.3f}"


def fig_fases():
    fig, axs = plt.subplots(1, 3, figsize=(LARGURA, 2.3))
    pca, X, T, m = ajustar(L0, 3)
    P = pca.transform(X)
    sc = axs[0].scatter(P[:, 0], P[:, 1], c=T, s=1.6, cmap=CMAP_T, norm=norma_T(C.TC), rasterized=True, linewidths=0)
    cb = fig.colorbar(sc, ax=axs[0], label="$T$", ticks=[1.0, C.TC, 3.6], pad=0.02, aspect=18)
    cb.ax.set_yticklabels(["1", "$T_c$", "3.6"]); cb.outline.set_visible(False)
    axs[0].set_xlabel("$p_1$"); axs[0].set_ylabel("$p_2$")
    rotulo(axs[0], "a", f"plano $(p_1, p_2)$, $L={L0}$")
    lam1, prev = [], []
    for L in C.LS:
        pc, Xl, Tl, ml = ajustar(L, 2)
        N = L * L
        lam1.append(pc.explained_variance_[0])
        prev.append(N * np.mean([np.mean(ml[Tl == t] ** 2) for t in C.TEMPS]) - N * np.mean(ml) ** 2)
        # projeção SEM a centragem do sklearn (transform subtrai a média do conjunto, que não é
        # simétrica entre +m e -m e criaria uma variância artificial de |p1| a baixa T)
        p1 = Xl @ pc.components_[0] / np.sqrt(N)
        var_abs = np.array([N * np.var(np.abs(p1[Tl == t])) / t for t in C.TEMPS])
        axs[1].plot(prev[-1], lam1[-1], MARCA_L[L], ms=6, color=COR_L[L], label=f"$L={L}$", zorder=3)
        axs[2].plot(C.TEMPS, var_abs, MARCA_L[L] + "-", ms=2.2, lw=0.8, color=COR_L[L])
    lam1, prev = np.array(lam1), np.array(prev)
    xx = np.array([prev.min() * 0.5, prev.max() * 2])
    axs[1].plot(xx, xx, color=INK, ls=":", lw=0.7)
    axs[1].set_xscale("log"); axs[1].set_yscale("log")
    axs[1].set_xlabel(r"$N\,(\overline{m^2}-\overline{m}^{\,2})$, todo o conjunto")
    axs[1].set_ylabel(r"maior autovalor $\lambda_1$")
    rotulo(axs[1], "b", r"$\lambda_1$ e a variância de $\sqrt{N}\,m$")
    axs[1].legend(loc="lower right")
    linha_tc(axs[2], C.TC)
    axs[2].set_yscale("log"); axs[2].set_xlabel("$T$"); axs[2].set_xticks([1, 2, 3])
    axs[2].set_ylabel(r"$N\,\mathrm{var}(|p_1|/\sqrt{N})/T$")
    rotulo(axs[2], "c", "flutuação de $|p_1|$ em cada $T$")
    salvar(fig, "fig06_pca_fases")
    _r = np.max(np.abs(lam1 / prev - 1)) * 100                    # nunca escrever "0.0%"
    num["LamRazao"] = f"{_r:.2f}" if _r >= 0.005 else "0.005"


if __name__ == "__main__":
    fig_estrutura()
    fig_fases()
    num.gravar()
