"""
importar_externo.py — usar configurações geradas pelo SEU Monte Carlo em C ou Fortran
=====================================================================================

O resto do projeto só precisa de ../dados/dataset_L{L}.npz com as chaves S, T, cadeia, m, e
(ver etapa1_gerar_dados.py). Este script monta esse arquivo a partir de binários "crus".

Formato esperado: um arquivo por (L, T, cadeia), com nome
      externo/L{L}_T{T:.4f}_c{cadeia}.bin
contendo n configurações seguidas, cada uma com L*L spins em int8 (+1/-1).

  C:        int8_t s[L][L];  ...  fwrite(s, sizeof(int8_t), L*L, fp);      (uma vez por amostra)
  Fortran:  integer(kind=1) :: s(L,L)
            open(10, file=nome, access='stream', form='unformatted', status='replace')
            write(10) s                                                     (uma vez por amostra)
  Atenção: Fortran grava por COLUNAS; lido em Python vira a transposta. Para o Ising na rede
  quadrada isso não importa (a física é a mesma), mas importa se você comparar sítio a sítio.

Uso:  python importar_externo.py 32 externo/      ->  ../dados/dataset_L32.npz
      Depois rode as etapas 2 a 6 normalmente (a etapa 1 não sobrescreve um .npz existente).
"""
import glob
import os
import re
import sys
import numpy as np
import config as C
import ising_mc as mc


def importar(L, pasta):
    S, T, cad = [], [], []
    arquivos = sorted(glob.glob(os.path.join(pasta, f"L{L}_T*_c*.bin")))
    if not arquivos:
        sys.exit(f"nenhum arquivo L{L}_T*_c*.bin em {pasta}")
    for arq in arquivos:
        t, c = re.search(r"_T([0-9.]+)_c(\d+)\.bin$", arq).groups()
        x = np.fromfile(arq, dtype=np.int8)
        if x.size % (L * L):
            sys.exit(f"{arq}: tamanho {x.size} não é múltiplo de L*L = {L * L}")
        x = x.reshape(-1, L, L)
        assert set(np.unique(x)) <= {-1, 1}, f"{arq}: spins devem ser +1/-1 em int8"
        S.append(x); T.append(np.full(len(x), float(t))); cad.append(np.full(len(x), int(c), np.int8))
        print(f"  {os.path.basename(arq)}: {len(x)} configurações")
    S, T, cad = np.concatenate(S), np.concatenate(T), np.concatenate(cad)
    faltam = [float(x) for x in sorted(set(np.round(C.TEMPS, 4)) - set(np.round(T, 4)))]
    if faltam:
        print(f"  aviso: temperaturas de config.TEMPS ausentes: {faltam[:5]}... (ajuste config.TEMPS)")
    np.savez_compressed(C.arquivo_dados(L), S=S, T=T, cadeia=cad, m=mc.magnetizacao(S), e=mc.energia(S))
    print(f"-> {C.arquivo_dados(L)}  ({len(S)} configurações)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    importar(int(sys.argv[1]), sys.argv[2])
