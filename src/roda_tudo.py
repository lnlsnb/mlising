"""
roda_tudo.py — reproduz TODO o artigo, do Monte Carlo à última figura
=====================================================================

Uso (a partir da pasta src/, com o ambiente conda ativado):
    python roda_tudo.py              # usa os dados já gerados, se existirem
    python roda_tudo.py --refazer    # apaga os dados e refaz tudo do zero

Tempos típicos num notebook de 4 núcleos (CPU, sem GPU):
    etapa 1 (Monte Carlo)  ~2 min | etapa 2 (PCA) ~1 min | etapa 3 (logística) <1 min
    etapa 4 (PyTorch)      ~5 min | etapa 5 (comparação) ~1 min | etapa 6 (vazamento) ~1 min
    etapa 7 (beta, fluxo)  segundos
As etapas 9 a 15 (sementes, tamanhos grandes, vazamento repetido) rodam à parte: ver o Makefile.
"""
import subprocess
import sys
import time

ETAPAS = ["etapa1_gerar_dados.py", "etapa2_pca.py", "etapa3_linear.py", "etapa4_redes.py",
          "etapa5_comparacao.py", "etapa6_vazamento.py", "etapa7_beta_fluxo.py", "etapa8_binder_paisagem.py"]

if __name__ == "__main__":
    extra = ["--refazer"] if "--refazer" in sys.argv else []
    t00 = time.time()
    for e in ETAPAS:
        print(f"\n=== {e} " + "=" * (60 - len(e)))
        t0 = time.time()
        args = [sys.executable, e] + (extra if e == "etapa1_gerar_dados.py" else [])
        r = subprocess.run(args)
        if r.returncode != 0:
            sys.exit(f"!!! {e} falhou (código {r.returncode}); corrija e rode de novo.")
        print(f"--- {e}: {time.time() - t0:.0f} s")
    print(f"\nTudo pronto em {(time.time() - t00) / 60:.1f} min. Agora, da raiz: make artigo")
