# F18 CONFIRMATÓRIO (13/11 17:55 - 20:22). Qwen-FT, decomposição em quatro braços (V, M, U, R fixo) no mesmo processo

Qwen2.5-0.5B com fine-tuning completo de FFN + cabeça, CLINC150 "plus" sem OOS como classificação class-IL, 10 domínios
(banking credit_cards kitchen_and_dining home auto_and_commute travel utility work small_talk meta), 120 passos por
tarefa, lr 1e-5, batch 2, max_length 64, E* = 0,75, fp32. Braços: vanilla (V), hard_b0.75 (M, = F14 a F17),
reduced_lr (U, lr x 0,75 em toda a superfície treinável, sem máscara) e hard_random_fixed_b0.75 (R, = F16/F17:
mesma contagem protegida sobre um conjunto aleatório sorteado uma vez por run, seed + 500 000).
Banda nova de 12 seeds (700 a 711). Um processo por seed com os quatro braços, 4 seeds por placa nas GPUs 0 1 2,
~34 a 37 min por seed. Nenhuma seed falhou (12/12 exit=0 em results/f18_qwen_decomp_4arms.log), nenhuma rerodada,
nenhuma descartada.
Código: worktree /mnt/B-SSD/fachel/dh-qwen-decomp, branch exp/qwen-decomp-4arms, experiments/qwen_iso_plasticity.py
no commit 8cc07cf (mesmo código do F16/F17). Protocolo congelado no commit 3732c52
(docs/protocols/confirmatory_qwen_decomp_4arms.md), runner scripts/f18_qwen_decomp_4arms.sh, lançador
scripts/launch_f18.sh (lançado em 2026-11-13T17:55:00-03:00 com HEAD 3732c52, results/f18_launch.log), análise
scripts/analyze_qwen_decomp.py (novoenv, scipy; validada no F14 e no F17 antes da run). Suplemento de integridade
scripts/check_f18_integrity.py no commit 5d280f7 (18:10, depois do lançamento e antes do primeiro manifest, seed 702
às 18:29; não lê endpoint).
Runs: results/f18_qwen_decomp_4arms/seed<s>/manifest.json (12/12 seeds x 4 braços).

LEITURA CONGELADA (protocolo, escrita antes da run): endpoint primário retenção da tarefa 0, seleção M - R fixo, t
pareado bicaudal, alfa 0,05, teste único. CONFIRMADO se média > 0 e p < 0,05; REFUTADO se IC 95% inclui 0 ou média
<= 0. Secundários descritivos: plasticidade U - V, forma R - U, M - U (réplica do F14), M - V e a soma dos três termos
versus M - V; os mesmos em FAA e aquisição da última tarefa; médias absolutas; teste do sinal. O F14 continua o
confirmatório de M - U, o F16 continua REFUTADO e o F17 continua o confirmatório de M - R com 20 seeds.

SUPLEMENTO DE INTEGRIDADE (literal, scripts/check_f18_integrity.py):

```
manifests: 12/12
INTEGRIDADE F18: OK
```

SAÍDA DA ANÁLISE PRÉ-REGISTRADA (literal, results/f18_qwen_decomp_4arms/analysis_preregistered.txt):

```
manifests: results/f18_qwen_decomp_4arms/seed*/manifest.json
braços presentes: ['M hard_b0.75', 'R hard_random_fixed_b0.75', 'U reduced_lr (mean factor)', 'V vanilla']

INTEGRIDADE
  seeds com os quatro braços: 12 [700, 701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711]
  OK: hard binário em M e R; mesma contagem protegida; conjunto fixo de R constante entre fronteiras e diferente do de M; U sem máscara e com lr escalado

PRIMÁRIO: seleção, retenção da tarefa 0, M - R(fixo), t pareado bicaudal, alfa 0,05, teste único
  M - R: +4.25 pp IC95 [+2.31; +6.19] p 5.42e-04 a favor 11/12 p sinal 0.0010 -> CONFIRMADO

SECUNDÁRIOS (descritivos, sem correção; positivo = primeiro braço melhor)
  retention_first_task
    reduced_lr - vanilla: +0.47 pp [-1.31; +2.25] 5/12 p 0.572
    hard_random_fixed_b0.75 - reduced_lr: +0.83 pp [-1.28; +2.95] 6/12 p 0.404
    hard_b0.75 - hard_random_fixed_b0.75: +4.25 pp [+2.31; +6.19] 11/12 p 0.001
    hard_b0.75 - reduced_lr: +5.08 pp [+2.53; +7.63] 10/12 p 0.001
    hard_b0.75 - vanilla: +5.56 pp [+3.12; +7.99] 12/12 p 0.000
  final_average_accuracy
    reduced_lr - vanilla: +3.57 pp [+0.28; +6.87] 8/12 p 0.036
    hard_random_fixed_b0.75 - reduced_lr: -2.96 pp [-5.67; -0.25] 3/12 p 0.035
    hard_b0.75 - hard_random_fixed_b0.75: +4.26 pp [+2.52; +6.01] 12/12 p 0.000
    hard_b0.75 - reduced_lr: +1.30 pp [-1.00; +3.61] 6/12 p 0.240
    hard_b0.75 - vanilla: +4.88 pp [+2.14; +7.61] 10/12 p 0.002
  acquisition_last_task
    reduced_lr - vanilla: -0.06 pp [-2.16; +2.04] 6/12 p 0.955
    hard_random_fixed_b0.75 - reduced_lr: -0.33 pp [-2.26; +1.59] 7/12 p 0.710
    hard_b0.75 - hard_random_fixed_b0.75: -0.03 pp [-1.43; +1.37] 4/12 p 0.966
    hard_b0.75 - reduced_lr: -0.36 pp [-1.76; +1.04] 6/12 p 0.581
    hard_b0.75 - vanilla: -0.42 pp [-2.06; +1.23] 3/12 p 0.588

  decomposição da retenção da tarefa 0 (soma dos três termos = M - V)
    plasticidade U - V: +0.47 pp (9% do M - V)
    forma R - U: +0.83 pp (15% do M - V)
    seleção M - R: +4.25 pp (76% do M - V)
    soma: +5.56 pp vs M - V +5.56 pp

  médias por braço (retenção T0 / FAA / aquisição da última tarefa)
    M hard_b0.75 (n 12): ret 0.0728 FAA 0.4396 aq 0.8358
    R hard_random_fixed_b0.75 (n 12): ret 0.0303 FAA 0.3970 aq 0.8361
    U reduced_lr (mean factor) (n 12): ret 0.0219 FAA 0.4266 aq 0.8394
    V vanilla (n 12): ret 0.0172 FAA 0.3908 aq 0.8400
```

APLICAÇÃO: integridade OK (script de análise e suplemento). Primário CONFIRMADO: seleção M - R fixo +4,25 pp de
retenção da tarefa 0 [+2,31; +6,19], 11/12 seeds a favor, p 5,42e-04. A linha Qwen-FT da Tabela 1 passa a ter os
três termos na mesma run e a soma bate M - V (+0,47 + 0,83 + 4,25 = +5,56 pp, 12/12). A seleção é 76% de M - V; a
forma R - U (+0,83 pp, 6/12) e a plasticidade U - V (+0,47 pp, 5/12) não se distinguem de zero. Réplicas: M - U
+5,08 pp (10/12; F14 +5,67) e M - R +4,25 pp (F17 +5,25). Na FAA o padrão é outro: U - V +3,57 pp e R - U -2,96 pp,
ambos com IC fora de zero, e M - R +4,26 pp (12/12). Aquisição da última tarefa sem custo em nenhum contraste
(IC inclui zero). Retenção absoluta baixa (M 7,3%), perto do piso declarado no protocolo.
