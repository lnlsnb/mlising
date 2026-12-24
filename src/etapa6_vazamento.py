"""
etapa6_vazamento.py — ETAPA 6: VAZAMENTO DE DADOS (data leakage), o erro mais comum e mais silencioso
=====================================================================================================

O protocolo "ingênuo" de muitos tutoriais (e do primeiro rascunho deste projeto):
  * Metropolis puro, uma configuração salva A CADA varredura, partindo de spins todos +1;
  * todas as temperaturas juntas, rótulo = (T < Tc);
  * train_test_split ALEATÓRIO (80/20) sobre esse conjunto.

Perto de Tc o tempo de autocorrelação do Metropolis é de ~170 varreduras para L = 32 (etapa 1).
Então quase toda configuração de teste (96%: basta que uma das duas vizinhas no tempo caia no treino) tem uma
"irmã gêmea" no conjunto de treino. Um k-NN só precisa achar a gêmea e copiar o rótulo: na janela crítica, sua
acurácia sobe de cerca de 70% para cerca de 81% (média de 10 pares de cadeias, etapa 11), sem que ele tenha
aprendido nada a mais.

Protocolo honesto (o mesmo das outras etapas): treinar numa cadeia e testar numa cadeia
INDEPENDENTE (outra semente). Rodamos os DOIS protocolos com os MESMOS modelos e comparamos.

Figura: fig17_vazamento      Uso: python etapa6_vazamento.py   (~1-2 min)
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import config as C
import ising_mc as mc
import dados as D
from estilo import plt, salvar, rotulo, linha_tc, NumerosTex, LARGURA, COR_VAZA, COR_HONESTO, INK, INK2

num = NumerosTex("etapa6")
L = 32
N_CONSEC = 400          # configurações consecutivas por temperatura e por cadeia


def gerar():
    S, T, cad = [], [], []
    for k, t in enumerate(C.TEMPS):
        for c in (0, 1):
            x = mc.cadeia_metropolis(L, t, N_CONSEC, n_term=2000, seed=777 + 10 * k + c)
            S.append(x); T.append(np.full(N_CONSEC, t)); cad.append(np.full(N_CONSEC, c))
    return np.concatenate(S), np.concatenate(T), np.concatenate(cad)


def modelos():
    return {
        "k-NN ($k=5$)": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Floresta aleatória": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=C.SEMENTE_ML),
        "Reg. logística em $|m|$": lambda: LogisticRegression(max_iter=2000),
    }


def entrada(nome, S):
    if "|m|" in nome:
        return np.abs(D.achatar(S).mean(axis=1, keepdims=True))
    return D.achatar(S)


def acc_por_T(T, y, yhat):
    return np.array([(y[T == t] == yhat[T == t]).mean() for t in C.TEMPS])


if __name__ == "__main__":
    S, T, cad = gerar()
    y = (T < C.TC).astype(int)
    A = cad == 0
    # protocolo ingênuo: divisão aleatória dentro da cadeia 0
    itr, ite = train_test_split(np.where(A)[0], test_size=0.2, random_state=C.SEMENTE_ML)
    # protocolo honesto: treino = toda a cadeia 0 (mesmo tamanho de treino do ingênuo, subamostrado), teste = cadeia 1
    rng = np.random.default_rng(C.SEMENTE_ML)
    itr_h = rng.choice(np.where(A)[0], size=len(itr), replace=False)
    ite_h = np.where(~A)[0]
    R = {}
    for nome, f in modelos().items():
        R[nome] = {}
        for prot, (a, b) in {"aleatória": (itr, ite), "cadeias": (itr_h, ite_h)}.items():
            clf = f().fit(entrada(nome, S[a]), y[a])
            yhat = clf.predict(entrada(nome, S[b]))
            R[nome][prot] = (acc_por_T(T[b], y[b], yhat), D.acuracias(T[b], y[b], yhat))
            print(f"  {nome:28s} {prot:10s} global={R[nome][prot][1][0]:.3f} janela={R[nome][prot][1][2]:.3f}")

    # se a etapa 11 já rodou (dados/vazamento/par*.npz), o painel (d) mostra os pares de cadeias independentes, um a um,
    # com média e desvio padrão; senão, só o par desta etapa.
    import glob
    TAG = {"k-NN ($k=5$)": "KNN", "Floresta aleatória": "RF", "Reg. logística em $|m|$": "Absm"}
    pares = [dict(np.load(a)) for a in sorted(glob.glob(f"{C.DATA}vazamento/par*.npz"))]
    nomes = list(R)
    if len(pares) >= 2:
        jan = lambda n, p: np.array([100 * q[f"{TAG[n]}_{p}"][2] for q in pares])
    else:
        jan = lambda n, p: np.array([100 * R[n]["aleatória" if p == "aleat" else "cadeias"][1][2]])

    fig = plt.figure(figsize=(LARGURA, 2.75))
    esq, meio, dir_ = fig.subfigures(1, 3, width_ratios=[1.02, 1.0, 1.15])
    # (a) as duas séries temporais de m, na mesma escala
    k = np.argmin(np.abs(C.TEMPS - C.TC))
    sel = (T == C.TEMPS[k]) & A
    mm = S[sel].reshape(N_CONSEC, -1).mean(1)
    Sw = np.load(C.arquivo_dados(L))
    mw = Sw["m"][(Sw["T"] == C.TEMPS[k]) & (Sw["cadeia"] == 0)]
    a1, a2 = esq.subplots(2, 1, sharex=True)
    a1.plot(mm[:len(mw)], color=COR_VAZA, lw=1)
    a2.plot(mw, "o", ms=1.8, color=COR_HONESTO)
    for ax, txt in ((a1, "Metropolis, uma por varredura"), (a2, "Wolff + Metropolis (este trabalho)")):
        ax.set_ylim(-1.1, 1.1); ax.set_yticks([-1, 0, 1]); ax.set_ylabel("$m$")
        ax.text(0.0, 1.02, txt, transform=ax.transAxes, fontsize=7.8, color=INK2, va="bottom")
    a2.set_xlabel("configuração salva")
    rotulo(a1, "a", f"$m$ em $T={C.TEMPS[k]:.3f}\\approx T_c$", pad=15)
    # (b) acurácia por temperatura, k-NN, num único par de cadeias
    nm = "k-NN ($k=5$)"
    b = meio.subplots()
    b.axvspan(C.TC - 0.1, C.TC + 0.1, color="#efeeea", lw=0, zorder=0)
    linha_tc(b, C.TC)
    b.plot(C.TEMPS, 100 * R[nm]["aleatória"][0], "s-", ms=3, lw=0.9, color=COR_VAZA)
    b.plot(C.TEMPS, 100 * R[nm]["cadeias"][0], "o-", ms=3, lw=0.9, color=COR_HONESTO)
    b.set_xlim(1.88, 2.75); b.set_ylim(0, 106)
    b.set_xlabel("$T$"); b.set_ylabel("acurácia no teste (%)")
    rotulo(b, "b", "$k$-NN, um par de cadeias")
    # (c) janela crítica: barra = média dos pares (a partir de zero), traço = desvio padrão, pontos = os pares
    c = dir_.subplots()
    for j, (p, cor, marca, lab) in enumerate([("aleat", COR_VAZA, "s", "divisão aleatória (vaza)"),
                                              ("cadeia", COR_HONESTO, "o", "cadeias independentes")]):
        for i, n in enumerate(nomes):
            v = np.sort(jan(n, p))
            x0 = i + (-0.2 if j == 0 else 0.2)
            c.bar(x0, v.mean(), width=0.36, color=cor, alpha=0.38, lw=0)
            c.plot([x0 - 0.18, x0 + 0.18], [v.mean()] * 2, color=cor, lw=1.6, solid_capstyle="butt")
            c.errorbar(x0 + 0.08, v.mean(), v.std(ddof=1) if len(v) > 1 else 0, fmt="none", ecolor=INK, lw=1, capsize=2, zorder=4)
            c.plot(x0 - 0.06 + 0.045 * (np.arange(len(v)) % 3 - 1), v, marca, ms=2.8, color=cor, mec="white", mew=0.3, zorder=3)
            c.text(x0, 5, f"{v.mean():.0f}%", ha="center", va="bottom", fontsize=7.8, color=INK)
            if i == 0:
                b.plot([], [], marca + "-", ms=4, color=cor, label=lab)
    c.set_xticks(range(3)); c.set_xticklabels(["$k$-NN", "floresta\naleatória", "logística\nem $|m|$"], color=INK)
    c.set_xlim(-0.5, 2.5); c.set_ylim(0, 106); c.set_yticks([0, 20, 40, 60, 80, 100])
    c.grid(axis="x", visible=False); c.set_ylabel(r"acurácia em $|T-T_c|\leq0.1$ (%)")
    rotulo(c, "c", f"janela crítica, {len(pares)} pares" if len(pares) >= 2 else "janela crítica, um par")
    fig.legend(*b.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    salvar(fig, "fig17_vazamento")

    num["VazKNNAleat"] = f"{100 * R[nm]['aleatória'][1][2]:.0f}"
    num["VazKNNCadeia"] = f"{100 * R[nm]['cadeias'][1][2]:.0f}"
    nr = "Floresta aleatória"
    num["VazRFAleat"] = f"{100 * R[nr]['aleatória'][1][2]:.0f}"
    num["VazRFCadeia"] = f"{100 * R[nr]['cadeias'][1][2]:.0f}"
    na = "Reg. logística em $|m|$"
    if len(pares) >= 2:                      # em quantos pares a divisão aleatória ganhou?
        for n, tg in ((nm, "KNN"), (nr, "RF"), (na, "Absm")):
            ga = int((jan(n, "aleat") > jan(n, "cadeia")).sum())
            num[f"Vaz{tg}NAcima"] = str(ga)
            num[f"Vaz{tg}NAbaixo"] = str(int((jan(n, "aleat") < jan(n, "cadeia")).sum()))
    num["VazAbsmAleat"] = f"{100 * R[na]['aleatória'][1][2]:.0f}"
    num["VazAbsmCadeia"] = f"{100 * R[na]['cadeias'][1][2]:.0f}"
    num["VazKNNGlobalAleat"] = f"{100 * R[nm]['aleatória'][1][0]:.1f}"
    num["VazKNNGlobalCadeia"] = f"{100 * R[nm]['cadeias'][1][0]:.1f}"
    # fração das configurações de teste com uma vizinha no tempo no treino: 1 - (chance de as duas vizinhas caírem no teste)
    num["VazGemea"] = f"{100 * (1 - 0.2 ** 2):.0f}"
    num["NConsec"] = str(N_CONSEC)
    num.gravar()
