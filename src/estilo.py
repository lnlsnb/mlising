"""
estilo.py — aparência comum das figuras e utilidades de saída (não tem física aqui).

  salvar(fig, nome)          -> ../figuras/nome.pdf e .png, no tamanho em que a figura será impressa
  COR_L, COR_MODELO, CMAP_T  -> uma cor para cada tamanho, modelo e temperatura, igual em todas as figuras
  NumerosTex("cap4")         -> escreve numeros_cap4.tex (pasta config.TEX) com \newcommand's, para o LaTeX
                                citar os números calculados SEM copiá-los à mão.
"""
import matplotlib
matplotlib.use("Agg")                      # não abre janelas: só salva arquivos
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from config import FIG, TEX, DATA, TAB
import os
import re

# --- vírgula decimal (padrão do português) em TODO o texto das figuras e nas macros do LaTeX -----
# Um único lugar: (1) todo texto que o matplotlib desenha passa por virgula_mpl (marcas dos eixos,
# legendas, anotações); (2) NumerosTex.gravar e as tabelas passam por virgula_tex.
# Dentro de $...$ o separador vira {,} (sem o espaço que o modo matemático põe depois da vírgula).
_DEC = re.compile(r"(?<=\d)\.(?=\d)")


def virgula_tex(s):
    """'2.284(1)' -> '2{,}284(1)'. Vale em texto e em modo matemático do LaTeX."""
    return _DEC.sub("{,}", s) if isinstance(s, str) else s


def virgula_mpl(s):
    """Mesma troca para o matplotlib: ',' fora de $...$ e '{,}' dentro."""
    if not isinstance(s, str) or "." not in s:
        return s
    partes = s.split("$")
    return "$".join(_DEC.sub("{,}" if i % 2 else ",", p) for i, p in enumerate(partes))


import matplotlib.text as _mtext
_set_text_original = _mtext.Text.set_text


def _set_text_virgula(self, s):
    _set_text_original(self, virgula_mpl(s) if isinstance(s, str) else s)


_mtext.Text.set_text = _set_text_virgula
plt.rcParams["axes.formatter.use_mathtext"] = False     # marcas dos eixos como texto simples ('0,5')
for _d in (FIG, TEX, DATA, TAB):
    os.makedirs(_d, exist_ok=True)
# =====================================================================================================
# TAMANHO: toda figura é desenhada no tamanho em que será impressa. Por isso as letras têm sempre o mesmo
# corpo (8,5 pt nos rótulos, 7,5 pt nas marcas e legendas), seja qual for a figura.
# =====================================================================================================
LARGURA = 6.85          # polegadas: as duas colunas do artigo (17,4 cm)
COLUNA = 3.29           # polegadas: uma coluna (8,35 cm)

# =====================================================================================================
# CORES: cada coisa tem UMA cor, a mesma em todas as figuras, nos slides e na página do projeto.
#   temperatura    do azul (frio) ao vermelho (quente), com o amarelo exatamente em Tc;
#                  fase ordenada = azul, fase desordenada = laranja
#   tamanho L      16 = turquesa, 32 = azul, 64 = roxo, 128 = rosa
#   modelos        logística em |m| = âmbar, mlp2 = laranja-avermelhado, mlp100 = marrom, CNN = verde
#   grandezas      limiar em |m| = âmbar, limiar em energia = verde (a cor da CNN, que mede a energia)
#   vermelho       armadilha (vazamento de dados)          preto = resultado exato
# As quatro cores de L e as dos modelos continuam distintas para quem não separa vermelho de verde.
# Cada série tem também o seu símbolo, para que nada dependa só da cor.
# =====================================================================================================
INK, INK2 = "#111111", "#5a5955"
COR_ORD, COR_DES = "#1d63d8", "#f0560f"
COR_L = {16: "#00b2c8", 32: "#1a5cf0", 64: "#7a1a9c", 128: "#ec1e6c"}
MARCA_L = {16: "o", 32: "s", 64: "^", 128: "D"}
COR_M, COR_E = "#e69a00", "#129c58"                    # limiar em |m|; limiar em energia
COR_M_TXT = "#a86a00"                                  # o mesmo âmbar, mais escuro, para letras
COR_VAZA, COR_HONESTO = "#d7263d", "#0077b6"           # divisão aleatória; cadeias independentes
COR_MODELO = {"logreg_bruto": "#7b8794", "logreg_m": "#00897b", "logreg_calibre": "#c2185b",
              "logreg_absm": COR_M, "knn": "#4a5fa5", "rf": "#5f6a12", "sk_mlp100": "#b5705a",
              "mlp2": "#f0561d", "mlp100": "#7d2a12", "cnn": COR_E, "cnn_transf": COR_E}
MARCA_MODELO = {"logreg_bruto": "v", "logreg_m": "^", "logreg_calibre": "s", "logreg_absm": "D", "knn": "P",
                "rf": "X", "sk_mlp100": "<", "mlp2": "s", "mlp100": "^", "cnn": "o", "cnn_transf": "o"}
CMAP_T = LinearSegmentedColormap.from_list("temperatura", [      # a cor muda mais depressa perto de Tc (0,5)
    (0.00, "#12307f"), (0.20, "#1d63d8"), (0.41, "#14b4dc"), (0.46, "#4cc56a"), (0.50, "#ffc800"),
    (0.57, "#ff8f00"), (0.76, "#ee4310"), (1.00, "#a8120c")])
CMAP_PESO = LinearSegmentedColormap.from_list(          # pesos: roxo < 0, branco = 0, laranja > 0
    "pesos", ["#4a0c8a", "#8a45d8", "#cdb0f2", "#ffffff", "#ffc27a", "#ff8c1a", "#c24e00"])


def norma_T(tc, tmin=1.0, tmax=3.6):
    """Cor da temperatura com o amarelo exatamente em Tc."""
    return TwoSlopeNorm(vmin=tmin, vcenter=tc, vmax=tmax)


def cor_T(T, tc):
    return CMAP_T(norma_T(tc)(T))


plt.rcParams.update({
    # STIX vem com o matplotlib: letras e símbolos matemáticos na mesma fonte, em qualquer computador
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.8, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
    "legend.fontsize": 7.8, "axes.titlelocation": "left", "axes.titlepad": 5, "axes.labelpad": 2.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.major.pad": 2.2, "ytick.major.pad": 2.2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#eae9e6", "grid.linewidth": 0.5, "lines.linewidth": 1.1, "lines.markersize": 3,
    "lines.markeredgewidth": 0.6, "errorbar.capsize": 0,
    "figure.dpi": 110, "savefig.dpi": 300,
    "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.03,
    "figure.constrained_layout.w_pad": 0.03, "figure.constrained_layout.wspace": 0.04,
    "figure.constrained_layout.hspace": 0.04,
    "legend.frameon": False, "legend.handlelength": 1.5, "legend.handletextpad": 0.5, "legend.borderpad": 0.2,
    "legend.labelspacing": 0.35, "legend.borderaxespad": 0.3, "legend.columnspacing": 1.2,
})


def rotulo(ax, letra, texto=None, **kw):
    """título de painel padronizado, alinhado à esquerda: letra em negrito e um texto curto."""
    ax.set_title(rf"$\mathbf{{({letra})}}$" + (f" {texto}" if texto else ""), loc="left", **kw)


def linha_tc(ax, tc, eixo="x", **kw):
    """Tc de Onsager: sempre a mesma linha tracejada, em todas as figuras."""
    kw = {"color": INK, "ls": (0, (4, 2.5)), "lw": 0.8, "zorder": 1, **kw}
    (ax.axvline if eixo == "x" else ax.axhline)(tc, **kw)


def faixas_treino(ax, baixo, alto, esq, dir_):
    """Temperaturas usadas no treino: azul claro = ordenada, laranja claro = desordenada."""
    ax.axvspan(esq, baixo, color=COR_ORD, alpha=0.09, lw=0, zorder=0)
    ax.axvspan(alto, dir_, color=COR_DES, alpha=0.09, lw=0, zorder=0)


def sem_eixos(ax):
    """Para imagens (configurações e mapas de pesos): só uma moldura fina."""
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#b9b8b3")


def salvar(fig, nome):
    fig.savefig(FIG + nome + ".pdf")
    fig.savefig(FIG + nome + ".png", dpi=300)          # 300 dpi: exigência típica de revista
    plt.close(fig)
    print("  figura ->", nome)


class NumerosTex:
    """Acumula pares (nome, valor) e grava numeros_<cap>.tex (pasta config.TEX) como macros LaTeX.
    Ex.: n = NumerosTex("cap4"); n["GamaNu"] = "1.749(4)"; n.gravar()  ->  \\GamaNu no texto."""

    def __init__(self, cap):
        self.cap, self.d = cap, {}

    def __setitem__(self, k, v):
        assert k.isalpha(), "nomes de macro LaTeX só podem ter letras"
        self.d[k] = v

    def gravar(self):
        with open(TEX + f"numeros_{self.cap}.tex", "w") as fh:
            for k, v in self.d.items():
                fh.write(f"\\newcommand{{\\{k}}}{{{virgula_tex(str(v))}}}\n")    # vírgula decimal
        print(f"  números -> {TEX}numeros_{self.cap}.tex ({len(self.d)} macros)")


def com_erro(x, dx):
    """Formata 1.7493 +- 0.0042 como '1.749(4)' (notação de físico)."""
    import math
    if not (dx > 0) or not math.isfinite(dx):
        return f"{x:.4f}"
    casas = max(0, -int(math.floor(math.log10(dx))))
    err = round(dx * 10 ** casas)
    if err >= 10 and casas > 0:
        casas -= 1
        err = round(dx * 10 ** casas)
    return f"{x:.{casas}f}({err})"


def eixo_L(ax, Ls, eixo="x"):
    """Eixo logarítmico com os próprios valores de L como marcas (8, 16, 32...) em vez de 10^1, 2x10^1."""
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter, NullLocator
    a = ax.xaxis if eixo == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(list(Ls)))
    a.set_major_formatter(FixedFormatter([str(v) for v in Ls]))
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())
