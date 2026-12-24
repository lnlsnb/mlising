"""
etapa4_redes.py — ETAPA 4: redes neurais em PyTorch (e o que elas aprendem)
==========================================================================

Três redes, do mínimo ao "padrão de mercado":

  mlp2   N -> 2 neurônios ocultos (sigmoide) -> 1 saída              2N + 5 parâmetros
         A rede MÍNIMA capaz de respeitar a simetria Z2 (Kim & Kim, 2018): com dois neurônios,
         um "olha" para m > 0 e o outro para m < 0; a saída combina os dois em algo como |m|.
         Compare com a regressão logística (1 neurônio) da etapa 3, que falha nos dados brutos.

  mlp100 N -> 100 ocultos (sigmoide) -> 1                              ~100 N parâmetros
         A arquitetura de Carrasquilla & Melko (Nature Physics, 2017).

  cnn    conv 3x3 (8 filtros) -> ReLU -> conv 3x3 (16) -> ReLU -> média global -> 1
         ~1,3 mil parâmetros, INDEPENDENTE de L (padding circular = contorno periódico,
         média global = invariância por translação). Por isso também a treinamos em L = 32
         e a APLICAMOS, sem retreinar, nas outras redes ("cnn_transf").

Treino: Adam, entropia cruzada binária, minilotes de 64; todas as épocas são rodadas, e guardamos os pesos
da época de menor perda de validação, AUMENTO DE DADOS pelas simetrias da rede (translação, rotação,
s -> -s). Sem o aumento, com N = 4096 entradas e ~3 mil exemplos, as redes densas DECORAM o treino
(a perda de validação sobe) — ver a discussão no artigo. Mesmo protocolo de dados das etapas 3 e 5 (dados.conjuntos).

Saídas: ../dados/res_<nome>_L<L>.npz      Figuras: fig09_redes
Uso:    python etapa4_redes.py            (~5-10 min em CPU de 2 núcleos; GPU NÃO é necessária)
        python etapa4_redes.py --so-figura (só a figura, com as redes já treinadas)
"""
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import config as C
import dados as D
from ising_mc import energia
from estilo import (plt, salvar, rotulo, sem_eixos, NumerosTex, LARGURA, COR_MODELO, COR_ORD, COR_M, COR_E, CMAP_T, CMAP_PESO,
                    norma_T, INK2, INK)

torch.set_num_threads(max(1, torch.get_num_threads()))
DISP = "cuda" if torch.cuda.is_available() else "cpu"      # funciona igual em CPU
num = NumerosTex("etapa4")
L0 = 32


# =====================================================================================
# Arquiteturas
# =====================================================================================
class MLP(nn.Module):
    """Perceptron de uma camada oculta. A saída é um LOGIT (sem sigmoide): a sigmoide entra
    dentro da função de perda BCEWithLogitsLoss, que é numericamente mais estável."""

    def __init__(self, N, oculto):
        super().__init__()
        self.oculta = nn.Linear(N, oculto)
        self.saida = nn.Linear(oculto, 1)

    def forward(self, x):                       # x: (lote, L, L)
        h = torch.sigmoid(self.oculta(x.flatten(1)))
        return self.saida(h).squeeze(1)

    def ocultos(self, x):
        return torch.sigmoid(self.oculta(x.flatten(1)))


class CNN(nn.Module):
    def __init__(self, c1=8, c2=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1, padding_mode="circular"), nn.ReLU(),
            nn.Conv2d(c1, c2, 3, padding=1, padding_mode="circular"), nn.ReLU(),
        )
        self.saida = nn.Linear(c2, 1)

    def forward(self, x):                       # x: (lote, L, L) -> (lote, 1, L, L)
        h = self.conv(x.unsqueeze(1)).mean(dim=(2, 3))   # média global: qualquer L serve
        return self.saida(h).squeeze(1)


def n_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


# =====================================================================================
# Treino genérico
# =====================================================================================
def tensor(S):
    return torch.as_tensor(S, dtype=torch.float32)


def aumentar(xb, g):
    """Aumento de dados pelas SIMETRIAS do hamiltoniano: translação no toro (torch.roll),
    rotação de 90 graus e inversão global s -> -s. Cada minilote vira configurações "novas" com a
    mesma física; a rede não consegue mais decorar exemplos e é empurrada para funções invariantes."""
    L = xb.shape[-1]
    dx, dy = (int(v) for v in torch.randint(0, L, (2,), generator=g))
    k = int(torch.randint(0, 4, (1,), generator=g))
    xb = torch.rot90(torch.roll(xb, shifts=(dx, dy), dims=(1, 2)), k, dims=(1, 2))
    sinal = torch.randint(0, 2, (len(xb), 1, 1), generator=g).float() * 2 - 1
    return xb * sinal


def treinar(modelo, d, epocas, lr=1e-3, lote=64, semente=C.SEMENTE_ML, wd=0.0, aum=True):
    torch.manual_seed(semente)
    modelo.to(DISP)
    Xtr, ytr = tensor(d["S_tr"]), torch.as_tensor(d["y_tr"], dtype=torch.float32)
    Xva, yva = tensor(d["S_va"]).to(DISP), torch.as_tensor(d["y_va"], dtype=torch.float32).to(DISP)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=wd)
    perda = nn.BCEWithLogitsLoss()
    hist = {"treino": [], "val": []}
    melhor, estado = np.inf, None
    g = torch.Generator().manual_seed(semente)
    for ep in range(epocas):
        modelo.train()
        ordem = torch.randperm(len(Xtr), generator=g)
        soma = 0.0
        for k in range(0, len(Xtr), lote):
            idx = ordem[k:k + lote]
            xb = aumentar(Xtr[idx], g) if aum else Xtr[idx]
            xb, yb = xb.to(DISP), ytr[idx].to(DISP)
            opt.zero_grad()
            l = perda(modelo(xb), yb)
            l.backward()
            opt.step()
            soma += l.item() * len(idx)
        modelo.eval()
        with torch.no_grad():                          # validação em lotes (memória cabe em L=128)
            lb = lote_avaliacao(Xva.shape[-1])
            lv = sum(perda(modelo(Xva[k:k + lb]), yva[k:k + lb]).item() * len(yva[k:k + lb])
                     for k in range(0, len(yva), lb)) / len(yva)
        hist["treino"].append(soma / len(Xtr)); hist["val"].append(lv)
        if lv < melhor:                                   # guarda o melhor estado
            melhor, estado = lv, copy.deepcopy(modelo.state_dict())
    modelo.load_state_dict(estado)
    return hist


def lote_avaliacao(L):
    """Lote de avaliação ~ 1/N: 2048 configurações em L=32, 128 em L=128 (ativações da CNN ~ lote x 16 x L^2)."""
    return max(32, int(2048 * (32 / L) ** 2))


def taxa(nome, L):
    """Taxa de aprendizado. Na mlp2, o Adam move cada peso ~lr por passo, e a soma W = sum_i w_i ~ N lr:
    para N grande as sigmoides saturam antes de os dois neurônios se separarem (platô da fig10).
    Mantemos N*lr fixo a partir de L=32."""
    if nome == "mlp2" and C.ESCALA_TAXA_MLP2:
        return C.TAXA[nome] * min(1.0, (32 / L) ** 2)
    return C.TAXA[nome]


@torch.no_grad()
def prever(modelo, S, lote=None):
    lote = lote or lote_avaliacao(S.shape[-1])
    modelo.eval()
    out = [torch.sigmoid(modelo(tensor(S[k:k + lote]).to(DISP))).cpu().numpy()
           for k in range(0, len(S), lote)]
    return np.concatenate(out)


def fabricar(nome, N):
    return {"mlp2": lambda: MLP(N, 2), "mlp100": lambda: MLP(N, 100), "cnn": lambda: CNN()}[nome]()




def treinar_selecionado(nome, L, d, semente=C.SEMENTE_ML, aum=None):
    """mlp2: a paisagem de perda (fig10) tem um platô simétrico em que o treino pode ficar preso, e
    isso depende da taxa e da semente. Treinamos candidatos (taxas x sementes) e ficamos com o de
    MENOR PERDA DE VALIDAÇÃO (o teste nunca é olhado). Demais redes: um treino só."""
    aum = C.AUMENTO_DE_DADOS if aum is None else aum     # permite desligar o aumento (etapa 9)
    cands = [(C.TAXA[nome], semente)]
    if nome == "mlp2":
        taxas = sorted({C.TAXA[nome], taxa(nome, L)}, reverse=True)
        cands = [(lr, semente + k) for lr in taxas for k in range(C.SEMENTES_MLP2)]
    melhor = None
    for lr, sem in cands:
        torch.manual_seed(sem)
        modelo = fabricar(nome, L * L)
        hist = treinar(modelo, d, C.EPOCAS[nome], lr=lr, semente=sem, aum=aum)
        v = min(hist["val"])
        if melhor is None or v < melhor[0]:
            melhor = (v, modelo, hist, lr, sem)
    if len(cands) > 1:
        print(f"      {nome} L={L}: {len(cands)} candidatos; escolhido lr={melhor[3]:.1e}, semente={melhor[4]}, "
              f"perda de validação={melhor[0]:.4f}")
    return melhor[1], melhor[2]


# =====================================================================================
def rodar():
    guardados = {}
    for L in C.LS:
        d = D.conjuntos(L)
        for nome in ["mlp2", "mlp100", "cnn"]:
            t0 = time.time()
            modelo, hist = treinar_selecionado(nome, L, d)
            tempo = time.time() - t0
            p = prever(modelo, d["S_te"])
            D.salvar_resultado(nome, L, p, n_parametros(modelo), tempo,
                               hist_treino=hist["treino"], hist_val=hist["val"])
            acc = ((p > 0.5) == d["y_te"]).mean()
            print(f"  L={L:3d} {nome:7s} {n_parametros(modelo):7d} par.  {tempo:6.1f} s  acc={acc:.3f}")
            if L == L0:
                guardados[nome] = (modelo, hist, p)
        if L == L0:
            d0 = d
    # a CNN treinada em L0, aplicada a todos os L sem retreino
    cnn0 = guardados["cnn"][0]
    for L in C.LS:
        d = D.conjuntos(L)
        p = prever(cnn0, d["S_te"])
        D.salvar_resultado("cnn_transf", L, p, n_parametros(cnn0), 0.0)
    torch.save({n: (guardados[n][0].cpu().state_dict(), guardados[n][1]) for n in guardados}, ARQ_MODELOS)
    return d0, guardados


ARQ_MODELOS = f"{C.DATA}modelos_L{L0}.pt"


def carregar_modelos():
    """Recarrega as três redes treinadas em L0 (para refazer só a figura: --so-figura)."""
    salvo = torch.load(ARQ_MODELOS, weights_only=False)
    d = D.conjuntos(L0)
    g = {}
    for nome, (estado, hist) in salvo.items():
        modelo = fabricar(nome, L0 * L0)
        modelo.load_state_dict(estado)
        g[nome] = (modelo, hist, prever(modelo, d["S_te"]))
    return d, g


def figura(d, g):
    from scipy.stats import spearmanr
    fig = plt.figure(figsize=(LARGURA, 4.3))
    cima, baixo = fig.subfigures(2, 1, height_ratios=[1, 1.02])
    axs = cima.subplots(1, 3, width_ratios=[1, 1, 1.35])
    e, f, h = baixo.subplots(1, 3, width_ratios=[1.25, 1, 1.1])
    mlp2 = g["mlp2"][0].cpu()
    W = mlp2.oculta.weight.detach().numpy()
    v = mlp2.saida.weight.detach().numpy().ravel()
    # (a, b) pesos dos dois neurônios ocultos da mlp2, na mesma escala
    lim = np.percentile(np.abs(W), 99)
    for k in range(2):
        im = axs[k].imshow(W[k].reshape(L0, L0), cmap=CMAP_PESO, vmin=-lim, vmax=lim)
        sem_eixos(axs[k])
        rotulo(axs[k], "ab"[k], f"neurônio {k + 1}")
        axs[k].set_xlabel(f"$W_{k + 1}={W[k].sum():+.1f}$,  $v_{k + 1}={v[k]:+.1f}$")
    cb = cima.colorbar(im, ax=axs[:2], location="right", shrink=0.8, aspect=18, pad=0.02)
    cb.outline.set_visible(False); cb.set_label("peso $w_{ki}$")

    # (c) pré-ativações z_k = w_k.s + b_k dos dois neurônios ocultos contra m
    c = axs[2]
    with torch.no_grad():
        Z = mlp2.oculta(tensor(d["S_te"]).flatten(1)).numpy()
    p2 = g["mlp2"][2]
    for k, cor in enumerate([COR_MODELO["mlp2"], COR_ORD]):
        c.plot(d["m_te"], Z[:, k], ".", ms=1.1, color=cor, rasterized=True, mew=0)
        lado = -1 if W[k].sum() < 0 else 1
        c.text(lado * 0.72, 26, f"$z_{k + 1}$", color=cor, ha="center", va="center", fontsize=10)
    c.axhline(0, color=INK2, lw=0.7)
    c.set_xlabel("$m$"); c.set_ylabel(r"$z_k=\mathbf{w}_k\cdot\mathbf{s}+b_k$"); c.set_xticks([-1, 0, 1])
    c.set_ylim(top=34)
    rotulo(c, "c", "um neurônio para cada sinal de $m$")

    # (d) saída da CNN contra |m|
    am, pc = np.abs(d["m_te"]), g["cnn"][2]
    sc = e.scatter(am, pc, c=d["T_te"], s=2, cmap=CMAP_T, norm=norma_T(C.TC), rasterized=True, linewidths=0)
    cb = baixo.colorbar(sc, ax=e, label="$T$", ticks=[1.0, C.TC, 3.6], pad=0.02, aspect=18)
    cb.ax.set_yticklabels(["1", "$T_c$", "3.6"]); cb.outline.set_visible(False)
    e.set_xlabel("$|m|$"); e.set_ylabel("saída $P$ da CNN")
    rotulo(e, "d", "CNN: a saída contra $|m|$")
    num["RhoCNN"] = f"{spearmanr(am, pc).statistic:.3f}"
    num["RhoMLPdois"] = f"{spearmanr(am, p2).statistic:.3f}"
    # correlação DENTRO de cada temperatura da janela crítica, com |m| e com -e
    viva = [t for t in np.unique(d["T_te"]) if abs(t - C.TC) <= 0.1]
    en = energia(d["S_te"])
    dentro = lambda x, y: np.mean([spearmanr(x[d["T_te"] == t], y[d["T_te"] == t]).statistic for t in viva])
    # mlp2 só com as somas W_k (sem o ruído dos pesos individuais)
    vies, vd = mlp2.oculta.bias.detach().numpy(), mlp2.saida.bias.detach().numpy()[0]
    so_soma = (1 / (1 + np.exp(-(np.outer(d["m_te"], W.sum(axis=1)) + vies)))) @ v + vd
    num["RhoTMlpDois"] = f"{dentro(p2, am):.2f}"
    num["RhoTMlpDoisSoma"] = f"{dentro(so_soma, am):.2f}"

    # (e) que grandeza cada rede segue?
    rot = {"mlp2": "mlp2", "mlp100": "mlp100", "cnn": "CNN"}
    for y, nome in enumerate(["cnn", "mlp100", "mlp2"]):
        rm, re = dentro(g[nome][2], am), dentro(g[nome][2], -en)
        print(f"  {nome:7s} dentro de T: rho(|m|)={rm:.2f}  rho(-e)={re:.2f}")
        f.plot([rm, re], [y, y], "-", color="#c9c8c4", lw=2.2, zorder=1, solid_capstyle="round")
        f.plot(rm, y, "D", ms=5, color=COR_M, zorder=3, label="com $|m|$" if y == 0 else None)
        f.plot(re, y, "o", ms=5.5, color=COR_E, zorder=3, label="com $-e$" if y == 0 else None)
    f.set_yticks([0, 1, 2]); f.set_yticklabels(["CNN", "mlp100", "mlp2"], fontsize=8.5, color=INK)
    f.set_xlim(0.45, 1.02); f.set_ylim(-0.5, 3.1); f.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); f.grid(axis="y", visible=False)
    f.set_xlabel("correlação de postos em $T$ fixa")
    f.legend(loc="upper left", ncols=2, bbox_to_anchor=(0.0, 1.0))
    rotulo(f, "e", "que grandeza a rede segue?")

    # (f) curvas de aprendizado
    for nome in ["mlp2", "mlp100", "cnn"]:
        hist = g[nome][1]
        ep = np.arange(1, len(hist["treino"]) + 1)
        h.semilogy(ep, hist["treino"], "-", color=COR_MODELO[nome], lw=1.1)       # contínua = treino
        h.semilogy(ep, hist["val"], "--", color=COR_MODELO[nome], lw=0.9)         # tracejada = validação
    h.set_xlabel("época"); h.set_ylabel("entropia cruzada")
    h.set_ylim(3e-4, 2); h.set_xlim(0, 153)
    h.text(108, 0.060, "mlp2", color=COR_MODELO["mlp2"], fontsize=8.5)
    h.text(85, 7.4e-4, "mlp100", color=COR_MODELO["mlp100"], fontsize=8.5, va="center")
    h.text(19, 7e-4, "CNN", color=COR_MODELO["cnn"], fontsize=8.5)
    rotulo(h, "f", "curvas de aprendizado")
    salvar(fig, "fig09_redes")
    num["SomaWUm"] = f"{W[0].sum():+.1f}"
    num["SomaWDois"] = f"{W[1].sum():+.1f}"


if __name__ == "__main__":
    import sys
    print(f"  PyTorch {torch.__version__}, dispositivo: {DISP}, {torch.get_num_threads()} threads")
    t0 = time.time()
    d, g = carregar_modelos() if "--so-figura" in sys.argv else rodar()
    figura(d, g)
    num["ParMLPdois"] = f"{n_parametros(MLP(L0 * L0, 2)):,}".replace(",", r"\,")
    num["ParMLPcem"] = f"{n_parametros(MLP(L0 * L0, 100)):,}".replace(",", r"\,")
    num["ParCNN"] = f"{n_parametros(CNN()):,}".replace(",", r"\,")
    num["TempoEtapaQuatro"] = f"{(time.time() - t0) / 60:.0f}"
    num.gravar()
    print(f"etapa 4 concluída em {time.time() - t0:.0f} s")
