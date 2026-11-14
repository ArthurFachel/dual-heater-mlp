# Protocolo confirmatório F19: UPGD decomposto no MLP Split-MNIST (plasticidade, forma, seleção)

Status: CONGELADO antes de qualquer seed deste protocolo (commit que adiciona este arquivo,
junto com scripts/analyze_f19.py, scripts/run_f19_upgd.py e scripts/launch_f19.sh).
Plano: /home/fachel/.hermes/plans/2026-11-13_204500-icml-paper-readiness.md, T1
(no plano antigo ~/Desktop/dual-heat-direcoes/plano-icml/01_tarefas.md o item se chamava "F18").

## Por que este run existe
O artigo decompõe o ganho de um método de proteção em três termos: plasticidade (U - V), forma
(R - U) e seleção (M - R). Até aqui a decomposição só foi aplicada ao nosso método (SlowHeat).
F19 passa um método externo, UPGD (Elsayed e Mahmood, ICLR 2024), pelos mesmos três termos.

## Host
Split-MNIST, FROZEN_CONFIG de experiments/confirmatory_split_mnist.py (MLP 256-128, 5 tarefas,
10 épocas, 1000/classe, replay 20/classe), baseline replay, device cpu. O otimizador AdamW do
replay é trocado por UPGD (src/dual_heater/upgd.py, primeira ordem, escala global; fórmula
conferida contra o código oficial em docs/notes/upgd_reference.md), weight decay 0.
Escolha nossa, declarada: UPGD foi desenhado para fluxos sem replay; aqui ele roda dentro do
replay (risco 1 do plano).

## Braços (4 no mesmo processo por seed, mesma init, mesmos dados, mesmo stream de ruído)
- V `replay_upgd_vanilla`: fator 1 (SGD + ruído gaussiano).
- M `replay_upgd`: fator UPGD `1 - sigmoid((u_traço / bc) / max_global(u_traço))`, u = -g*w.
- U `replay_upgd_uniform`: fator constante E_cal = 0.499.
- R `replay_upgd_random_fixed`: o fator UPGD do próprio braço, permutado por parâmetro com uma
  permutação sorteada uma vez por run (gerador seed + 500000) e fixa em todos os passos.
  Multiconjunto de fatores de cada passo preservado; só muda quais pesos o recebem.
Runner: scripts/run_f19_upgd.py. Saída: results/f19_upgd_decomp.

## Hiperparâmetros (calibração exploratória, docs/notes/f19_calibration.md)
lr 0.03, sigma 0.001, beta_utility 0.999, E_cal 0.499, weight_decay 0.
Regra escrita antes da grade (commit e8d6704): maior FAA média de V sobre lr {0.01, 0.03} x
sigma {1e-4, 1e-3} nas seeds exploratórias 29000003 + 7001k (k = 0..2); E_cal = média do
factor_mean final de M nessa célula, 3 casas. Resultado: V 0.7599 em (0.03, 0.001); E_M
0.499144 / 0.499195 / 0.499308 -> 0.499.

## Seeds
23000011 + 8501k, k = 0..19 (23000011 ... 23161530). Verificação antes do congelamento
(scripts/check_f19_seeds.sh): nenhum diretório seed_<n> em /mnt/B-SSD/fachel; nenhum
`"seed": <n>` em json de results/runs de dh-*, dual-heater-mlp e ncp; nenhum inteiro isolado em
py/md/sh/yaml/txt de scripts, experiments, goals e docs desses repos nem em dual-heat-direcoes
(única ocorrência: a nota de calibração do próprio F19). O grep literal do plano
(`2300001[1-9]\|230000[0-9][0-9]`) acha só substrings de floats em JSON antigos (falsos
positivos), por isso foi trocado pela verificação acima.

## Integridade (lida ANTES do primário; falha invalida, não se reinterpreta)
- G1: 20/20 seeds do protocolo, 4 braços em summary.csv e results.json, upgd_history com 5
  entradas não nulas por braço.
- G2: config.json de cada seed com upgd_lr 0.03, upgd_sigma 0.001, upgd_beta_utility 0.999,
  upgd_uniform_factor 0.499 e exatamente os 4 braços.
- G3: factor_mean de V = 1 em todas as fronteiras (tolerância 1e-12).
- G4: |factor_mean de U - E_cal| < 1e-6. (O plano dizia 1e-9; o fator é um tensor float32 e
  float32(0.499) = 0.49900001287, então 1e-9 falharia por representação. Medido em smoke.)
- G5: digest da permutação de R presente e igual nas 5 fronteiras; V, M e U sem permutação.
- G6: 0 < E_M, E_R < 1 e |E_M - E_R| <= 0.01 por seed. (O plano pedia igualdade em 1e-6; não vale,
  porque R permuta o fator da SUA trajetória, não o de M. Na calibração |E_M - E_R| ficou em
  2.7e-4 a 4.0e-4; 0.01 dá ~30x de folga.)
- Reportado, não falha: |E_M - E_cal| por seed; desvio > 0.05 em qualquer seed é listado.
- Seed que falhar é rerodada com a mesma seed e o fato é reportado. Nenhuma seed descartada.

## Primário
Seleção = FAA(M) - FAA(R), final_average_accuracy ao fim da última tarefa, pareado por seed,
t pareado bicaudal, alfa 0.05, teste único (sem Holm).
- CONFIRMADO: média > 0 e p < 0.05.
- REFUTADO: IC 95% inclui 0 ou média <= 0. Se o IC inteiro ficar dentro de +-0.5 pp, reportar
  como nulo limitado.

## Secundários (descritivos, sem correção, todos reportados, nenhum promovido)
Em FAA: plasticidade U - V, forma R - U, M - U, M - V; esquecimento M - R; sinal; tabela por seed
com FAA dos 4 braços, E_M e E_R.

## Análise
scripts/analyze_f19.py, rodar com /home/fachel/novoenv/bin/python (scipy):
`analyze_f19.py results/f19_upgd_decomp | tee results/f19_upgd_decomp/analysis_preregistered.txt`.
Mudança após a calibração: upgd.py passou a somar o fator logado em float64 (1e37ddd), só log; o update é o mesmo.
Validada antes do congelamento na saída da calibração (results/f19_calibration/lr0.03_s0.001):
roda de ponta a ponta e imprime INVALID (3 seeds fora da banda, U = 0.5 != 0.499, como
esperado); com as constantes trocadas para a calibração (seeds exploratórias, E_cal 0.5) imprime
integridade OK. Os números da calibração não são lidos como resultado.

## Lançamento
`PROTO_COMMIT=<hash deste commit> bash scripts/launch_f19.sh`: recusa se HEAD != esse commit, se
a árvore não estiver limpa ou se já houver run_f19_upgd.py rodando. Um processo, 20 seeds em
sequência, CPU (CUDA_VISIBLE_DEVICES=""), nice 10, OMP_NUM_THREADS=6. Linha CPU da planilha
MOTOZ conferida (Fachel). Custo estimado pela calibração: ~30 s por seed (4 braços), ~10 min.

## Limitações declaradas
- Calibração tunou V, não UPGD (conservador para UPGD; um revisor pode dizer que UPGD ficou
  sub-tunado). FAA(V) ainda subia em lr 0.03, borda da grade; a grade não foi estendida.
- U usa E_cal congelado, não o E de M por seed (um processo por seed).
- Com a escala global oficial o fator de M fica em ~0.5 quase todo (E ~ 0.499), então U ~ M em
  média; o contraste M - R mede o que a alocação desse fator acrescenta.
- Um benchmark, um host (replay), MLP.
