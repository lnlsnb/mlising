"""
ising_mc.py — o "motor" físico: Monte Carlo do Ising 2D e resultados exatos
============================================================================

  wolff_aglomerado(S, p_add, pilha_i, pilha_j)   um aglomerado de Wolff (vira o aglomerado inteiro)
  metropolis_varredura(S, beta)                   N tentativas de Metropolis em sítios aleatórios
  amostrar(L, T, n, intervalo, n_term, seed)      cadeia de Markov que devolve n configurações (int8)
  cadeia_metropolis(L, T, n, seed)                configurações CONSECUTIVAS de Metropolis (uma por varredura)
                                                  — usada só para mostrar autocorrelação e vazamento de dados
  serie_m_metropolis(L, T, n, seed)               só a série de m do Metropolis, sem guardar as configurações
                                                  (cadeias muito longas, para medir o tempo de autocorrelação)
  m_onsager(T), e_onsager(T)                      magnetização e energia por spin exatas (rede infinita)

Por que Wolff + Metropolis?  Perto de T_c o Metropolis sofre "desaceleração crítica": o tempo de
autocorrelação cresce como L^z, z ~ 2.17. Configurações consecutivas ficam quase iguais, e um
classificador treinado com elas aprende a reconhecer "vizinhas no tempo", não a física.
O algoritmo de Wolff vira aglomerados inteiros e quase elimina esse problema (z ~ 0.25).
Entre duas amostras salvas fazemos `intervalo` varreduras equivalentes, cada uma com
n_cl ~ N/<tamanho do aglomerado> aglomerados (número FIXO, escolhido na termalização) e mais
uma varredura de Metropolis (que decorrelaciona bem a alta temperatura, onde os aglomerados são pequenos).
"""
import numpy as np
try:
    from numba import njit
except ImportError:                    # sem numba as funções rodam em Python puro (lento: só serve
    def njit(*a, **k):                 # para refazer figuras a partir de dados já gerados)
        return a[0] if a and callable(a[0]) else (lambda f: f)
from scipy.special import ellipk

TC = 2.0 / np.log(1.0 + np.sqrt(2.0))


# =====================================================================================
# Monte Carlo
# =====================================================================================
@njit(cache=True)
def _semente(s):
    np.random.seed(s)


@njit(cache=True)
def wolff_aglomerado(S, p_add, pi, pj):
    """Cresce um aglomerado a partir de um sítio aleatório, juntando vizinhos PARALELOS com
    probabilidade p_add = 1 - exp(-2/T), e vira todos. Devolve o tamanho do aglomerado."""
    L = S.shape[0]
    i0 = np.random.randint(L); j0 = np.random.randint(L)
    s0 = S[i0, j0]
    S[i0, j0] = -s0                       # virar ao entrar marca o sítio como visitado
    pi[0] = i0; pj[0] = j0
    topo = 1; tam = 1
    while topo > 0:
        topo -= 1
        i = pi[topo]; j = pj[topo]
        for k in range(4):
            if k == 0:
                a, b = (i + 1) % L, j
            elif k == 1:
                a, b = (i - 1) % L, j
            elif k == 2:
                a, b = i, (j + 1) % L
            else:
                a, b = i, (j - 1) % L
            if S[a, b] == s0 and np.random.random() < p_add:
                S[a, b] = -s0
                pi[topo] = a; pj[topo] = b
                topo += 1; tam += 1
    return tam


@njit(cache=True)
def metropolis_varredura(S, beta):
    """Uma varredura: N = L^2 tentativas de virar um spin escolhido ao acaso.
    dE = 2 s h, h = soma dos 4 vizinhos; aceita se dE <= 0 ou com prob. exp(-beta dE)."""
    L = S.shape[0]
    for _ in range(L * L):
        i = np.random.randint(L); j = np.random.randint(L)
        s = S[i, j]
        h = S[(i + 1) % L, j] + S[(i - 1) % L, j] + S[i, (j + 1) % L] + S[i, (j - 1) % L]
        dE = 2 * s * h
        if dE <= 0 or np.random.random() < np.exp(-beta * dE):
            S[i, j] = -s


@njit(cache=True)
def _amostrar(L, T, n, intervalo, n_term, seed):
    _semente(seed)
    beta = 1.0 / T
    p_add = 1.0 - np.exp(-2.0 * beta)
    S = np.ones((L, L), np.int8)
    for i in range(L):                    # início aleatório (T infinita)
        for j in range(L):
            if np.random.random() < 0.5:
                S[i, j] = -1
    pi = np.empty(L * L, np.int64); pj = np.empty(L * L, np.int64)
    # termalização + estimativa do tamanho médio do aglomerado
    soma = 0.0; cont = 0
    for t in range(n_term):
        virados = 0
        while virados < L * L:
            k = wolff_aglomerado(S, p_add, pi, pj)
            virados += k; soma += k; cont += 1
        metropolis_varredura(S, beta)
    n_cl = max(1, int(round(L * L / (soma / cont))))
    saida = np.empty((n, L, L), np.int8)
    for a in range(n):
        for v in range(intervalo):
            for c in range(n_cl):         # número FIXO de aglomerados: sem viés de tempo de parada
                wolff_aglomerado(S, p_add, pi, pj)
            metropolis_varredura(S, beta)
        saida[a] = S
    return saida


def amostrar(L, T, n, intervalo=2, n_term=500, seed=0):
    """n configurações de equilíbrio (array int8 n x L x L), separadas por `intervalo` varreduras."""
    return _amostrar(L, float(T), n, intervalo, n_term, seed)


@njit(cache=True)
def _cadeia_metropolis(L, T, n, n_term, seed):
    _semente(seed)
    beta = 1.0 / T
    S = np.ones((L, L), np.int8)
    for t in range(n_term):
        metropolis_varredura(S, beta)
    saida = np.empty((n, L, L), np.int8)
    for a in range(n):
        metropolis_varredura(S, beta)
        saida[a] = S
    return saida


def cadeia_metropolis(L, T, n, n_term=2000, seed=0):
    """Configurações CONSECUTIVAS (uma por varredura) de Metropolis puro, partindo de spins todos +1
    — exatamente o protocolo 'ingênuo' de muitos tutoriais. Útil para medir autocorrelação."""
    return _cadeia_metropolis(L, float(T), n, n_term, seed)


@njit(cache=True)
def _serie_m_metropolis(L, T, n, n_term, seed):
    _semente(seed)
    beta = 1.0 / T
    S = np.ones((L, L), np.int8)
    for t in range(n_term):
        metropolis_varredura(S, beta)
    m = np.empty(n)
    for a in range(n):
        metropolis_varredura(S, beta)
        soma = 0
        for i in range(L):
            for j in range(L):
                soma += S[i, j]
        m[a] = soma / (L * L)
    return m


def serie_m_metropolis(L, T, n, n_term=2000, seed=0):
    """Magnetização a cada varredura de Metropolis. Não guarda configurações, e por isso a cadeia pode ser
    muito mais longa que o tempo de autocorrelação, condição para medi-lo sem subestimar."""
    return _serie_m_metropolis(L, float(T), n, n_term, seed)


# =====================================================================================
# Observáveis
# =====================================================================================
def magnetizacao(S):
    """m = (1/N) sum_i s_i para cada configuração (S tem forma n x L x L)."""
    return S.reshape(len(S), -1).mean(axis=1, dtype=np.float64)


def energia(S):
    """e = -(1/N) sum_<ij> s_i s_j (ligações para a direita e para baixo, contorno periódico)."""
    S = S.astype(np.int16)
    viz = np.roll(S, -1, axis=1) + np.roll(S, -1, axis=2)
    return -(S * viz).reshape(len(S), -1).mean(axis=1, dtype=np.float64)


def tempo_autocorrelacao(x, c=6.0):
    """Tempo de autocorrelação integrado (janela automática de Sokal), em unidades de amostra."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    if x.var() == 0:
        return 0.5
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    tau = 0.5
    for W in range(1, n):
        tau += acf[W]
        if W >= c * tau:
            break
    return tau


# =====================================================================================
# Exato (Onsager / Yang), rede infinita
# =====================================================================================
def m_onsager(T):
    T = np.asarray(T, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        arg = 1.0 - np.sinh(2.0 / T) ** (-4)
        return np.where(T < TC, np.clip(arg, 0, None) ** 0.125, 0.0)


def e_onsager(T):
    K = 1.0 / np.asarray(T, float)
    kap = 2 * np.sinh(2 * K) / np.cosh(2 * K) ** 2
    t2 = np.tanh(2 * K) ** 2
    return -(1 / np.tanh(2 * K)) * (1 + (2 / np.pi) * (2 * t2 - 1) * ellipk(np.clip(kap ** 2, 0, 1 - 1e-16)))
