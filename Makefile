# =============================================================================
#  mlising — O que uma rede neural realmente aprende sobre o modelo de Ising?
#  Lenilson Torres Brito (UESPI) — licença CC BY-NC 4.0         (rodar desta pasta)
#
#  make ambiente   confere as bibliotecas
#  make figuras    etapas 1-8: refaz as figuras e os números do artigo   (~15 min, 2 núcleos)
#  make rapido     etapas 12, 13, 14 e 15: só leem dados/                (~2 min)
#  make robustez   etapas 9-15: sementes, L até 1024, vazamento repetido (horas; usa o que já está em dados/)
#
#  As figuras vão para figuras/; os números e as tabelas em LaTeX, para resultados/.
#  Para gerar as configurações de novo:  cd src && python roda_tudo.py --refazer
# =============================================================================
PY ?= python
.PHONY: ambiente figuras rapido robustez

ambiente:
	cd src && $(PY) verifica_ambiente.py

figuras:
	cd src && $(PY) roda_tudo.py

rapido:
	cd src && $(PY) etapa12_teto.py && $(PY) etapa9_sementes.py --so-analise && \
	$(PY) etapa13_sementes_fss.py && $(PY) etapa14_cnn_energia.py && $(PY) etapa15_colapso_tc.py

robustez:
	cd src && $(PY) etapa12_teto.py && $(PY) etapa11_vazamento_repetido.py && $(PY) etapa11b_vazamento_absm.py && \
	$(PY) etapa10_limiar_L_grande.py && $(PY) etapa9_sementes.py && $(PY) etapa6_vazamento.py && \
	$(PY) etapa13_sementes_fss.py && $(PY) etapa14_cnn_energia.py && $(PY) etapa15_colapso_tc.py
