# T3b CONFIRMATÓRIO (13/11 00:17 - 00:49). BERT CLINC150 soft 30, quatro braços no mesmo processo

BERT CLINC150 (google/bert_uncased_L-4_H-256_A-4), "plus" sem OOS, sem replay, class-incremental de 2 tarefas
(15 intenções cada), 4 épocas por tarefa, lr 5e-5, batch 32, seq 128, avaliação na validação. Orçamento 0,50
(FFN e atenção), máscara soft força 30, critério magnitude. Braços: vanilla (V), slowheat_magnitude_soft_b30 (M,
= F12), slowheat_uniform_soft_b30 (U, = F12) e slowheat_random_soft_b30 (R, modo novo `random_soft`: o vetor de
proteção soft é permutado entre unidades após cada consolidação; mesma contagem, mesmo multiconjunto de valores,
mesma plasticidade média que M).
Banda nova de 20 seeds por par (21.000.037 + 8.111k). 5 pares de domínio, 5 processos nas GPUs 0 1 2 (pares 1 e 4
na 0, 2 e 5 na 1, 3 na 2), 24 a 32 min por par. Desvio declarado em relação ao F12: GPU em vez de CPU, por decisão
do Fachel ("rode o T3b no Lab em todas as GPUs", 13/11).
Código: worktree /mnt/B-SSD/fachel/dh-conc2x2, branch exp/concentration-2x2, protocolo congelado no commit 1404837
(docs/protocols/confirmatory_t3b_bert_random_soft.md), runner scripts/run_t3b_bert_random_soft.py, análise
scripts/analyze_t3b.py (novoenv, scipy; validada no F12 antes da run).
Runs: results/t3b_bert_random_soft/<par>/budget_0.5/ (20/20 seeds x 4 braços por par). Nenhuma seed descartada.

LEITURA CONGELADA (protocolo, escrita antes da run): endpoint primário retenção T1 (M - R), t pareado bicaudal por
par, Holm sobre 5 pares, alfa 0,05. CONFIRMADO no par se média > 0 e p Holm < 0,05; REFUTADO se IC 95% inclui 0 ou
média <= 0. Leitura geral: CONFIRMA se >= 4 de 5 pares confirmados (mesma regra do F12). Secundários descritivos:
forma R - U, plasticidade U - V, M - U (réplica do F12), M - V, os mesmos em FAA e aquisição da T2, médias absolutas.

SAÍDA DA ANÁLISE PRÉ-REGISTRADA (literal):

```
INTEGRITY (before the primary)
  OK: all seeds have every arm; R is random_soft with the same strength and protected count as M

PRIMARY: task1_retention, selection M - R (t paired, Holm over 5 pairs)
  banking -> credit_cards          n 20  +3.87 pp IC95 [+3.00; +4.73] p 1.45e-08 Holm 4.36e-08 in favour 20/20 sign p 0.0000 -> CONFIRMED
  auto_and_commute -> travel       n 20  +4.37 pp IC95 [+3.47; +5.26] p 3.87e-09 Holm 1.55e-08 in favour 20/20 sign p 0.0000 -> CONFIRMED
  kitchen_and_dining -> home       n 20  +3.63 pp IC95 [+2.37; +4.90] p 8.78e-06 Holm 8.78e-06 in favour 20/20 sign p 0.0000 -> CONFIRMED
  small_talk -> meta               n 20  +3.62 pp IC95 [+2.63; +4.60] p 3.00e-07 Holm 6.00e-07 in favour 20/20 sign p 0.0000 -> CONFIRMED
  utility -> work                  n 20  +6.07 pp IC95 [+5.06; +7.07] p 1.11e-10 Holm 5.56e-10 in favour 20/20 sign p 0.0000 -> CONFIRMED
  Pairs confirmed: 5/5. Overall (>= 4 of 5): CONFIRMED

SECONDARY (descriptive, no correction; positive = first arm better)
  banking -> credit_cards (n 20)
    task1_retention          | shape R - U: -0.52 pp [-0.94; -0.09] p 1.9e-02 5/20 | plasticity U - V: +7.25 pp [+5.95; +8.55] p 3.9e-10 20/20 | M - U (F12 replica): +3.35 pp [+2.59; +4.11] p 1.8e-08 20/20 | M - V: +10.60 pp [+9.03; +12.17] p 1.5e-11 20/20
    final_average_accuracy   | shape R - U: -0.18 pp [-0.47; +0.10] p 1.9e-01 6/20 | plasticity U - V: +2.07 pp [+1.19; +2.94] p 9.3e-05 16/20 | M - U (F12 replica): +1.04 pp [+0.61; +1.47] p 7.4e-05 19/20 | M - V: +3.11 pp [+2.06; +4.16] p 6.0e-06 18/20
    task2_acquisition        | shape R - U: +0.15 pp [-0.28; +0.58] p 4.8e-01 10/20 | plasticity U - V: -3.12 pp [-4.23; -2.00] p 1.2e-05 1/20 | M - U (F12 replica): -1.27 pp [-1.86; -0.68] p 2.5e-04 3/20 | M - V: -4.38 pp [-5.66; -3.11] p 7.7e-07 1/20
    mean ret T1: magnitude 0.1888  uniform 0.1553  random 0.1502  vanilla 0.0828
  auto_and_commute -> travel (n 20)
    task1_retention          | shape R - U: -0.75 pp [-1.18; -0.32] p 1.6e-03 5/20 | plasticity U - V: +7.78 pp [+6.27; +9.30] p 1.6e-09 20/20 | M - U (F12 replica): +3.62 pp [+2.85; +4.38] p 6.0e-09 20/20 | M - V: +11.40 pp [+9.44; +13.36] p 2.0e-10 20/20
    final_average_accuracy   | shape R - U: -0.37 pp [-0.57; -0.17] p 1.1e-03 6/20 | plasticity U - V: +3.16 pp [+2.32; +3.99] p 2.0e-07 20/20 | M - U (F12 replica): +1.39 pp [+0.96; +1.83] p 2.1e-06 17/20 | M - V: +4.55 pp [+3.44; +5.66] p 6.0e-08 20/20
    task2_acquisition        | shape R - U: +0.02 pp [-0.17; +0.20] p 8.5e-01 6/20 | plasticity U - V: -1.47 pp [-1.91; -1.02] p 1.4e-06 0/20 | M - U (F12 replica): -0.83 pp [-1.18; -0.49] p 7.1e-05 2/20 | M - V: -2.30 pp [-2.99; -1.61] p 1.2e-06 0/20
    mean ret T1: magnitude 0.1725  uniform 0.1363  random 0.1288  vanilla 0.0585
  kitchen_and_dining -> home (n 20)
    task1_retention          | shape R - U: -0.40 pp [-0.71; -0.09] p 1.3e-02 3/20 | plasticity U - V: +4.88 pp [+3.20; +6.57] p 7.7e-06 18/20 | M - U (F12 replica): +3.23 pp [+2.10; +4.36] p 9.2e-06 19/20 | M - V: +8.12 pp [+5.72; +10.51] p 9.5e-07 20/20
    final_average_accuracy   | shape R - U: -0.16 pp [-0.45; +0.13] p 2.7e-01 9/20 | plasticity U - V: -0.64 pp [-1.80; +0.52] p 2.6e-01 8/20 | M - U (F12 replica): +0.73 pp [+0.06; +1.40] p 3.3e-02 13/20 | M - V: +0.09 pp [-1.40; +1.58] p 9.0e-01 11/20
    task2_acquisition        | shape R - U: +0.08 pp [-0.52; +0.69] p 7.8e-01 10/20 | plasticity U - V: -6.17 pp [-7.44; -4.89] p 4.2e-09 0/20 | M - U (F12 replica): -1.77 pp [-2.59; -0.94] p 2.5e-04 3/20 | M - V: -7.93 pp [-9.51; -6.35] p 2.3e-09 0/20
    mean ret T1: magnitude 0.1438  uniform 0.1115  random 0.1075  vanilla 0.0627
  small_talk -> meta (n 20)
    task1_retention          | shape R - U: -0.57 pp [-1.00; -0.13] p 1.4e-02 5/20 | plasticity U - V: +4.98 pp [+4.01; +5.95] p 1.6e-09 20/20 | M - U (F12 replica): +3.05 pp [+2.31; +3.79] p 4.9e-08 20/20 | M - V: +8.03 pp [+6.56; +9.50] p 5.8e-10 20/20
    final_average_accuracy   | shape R - U: -0.33 pp [-0.67; +0.00] p 5.3e-02 6/20 | plasticity U - V: +0.42 pp [-0.05; +0.90] p 7.9e-02 14/20 | M - U (F12 replica): +0.79 pp [+0.29; +1.29] p 3.7e-03 16/20 | M - V: +1.22 pp [+0.41; +2.03] p 5.4e-03 15/20
    task2_acquisition        | shape R - U: -0.10 pp [-0.61; +0.41] p 6.9e-01 5/20 | plasticity U - V: -4.13 pp [-4.73; -3.54] p 9.0e-12 0/20 | M - U (F12 replica): -1.47 pp [-1.95; -0.98] p 4.4e-06 1/20 | M - V: -5.60 pp [-6.29; -4.91] p 6.0e-13 0/20
    mean ret T1: magnitude 0.1308  uniform 0.1003  random 0.0947  vanilla 0.0505
  utility -> work (n 20)
    task1_retention          | shape R - U: -0.57 pp [-1.16; +0.03] p 6.2e-02 6/20 | plasticity U - V: +11.20 pp [+9.17; +13.23] p 5.1e-10 20/20 | M - U (F12 replica): +5.50 pp [+4.50; +6.50] p 4.8e-10 20/20 | M - V: +16.70 pp [+14.24; +19.16] p 1.4e-11 20/20
    final_average_accuracy   | shape R - U: -0.08 pp [-0.43; +0.26] p 6.2e-01 9/20 | plasticity U - V: +4.09 pp [+3.03; +5.15] p 1.4e-07 20/20 | M - U (F12 replica): +2.54 pp [+2.03; +3.05] p 2.9e-09 20/20 | M - V: +6.63 pp [+5.41; +7.86] p 6.7e-10 20/20
    task2_acquisition        | shape R - U: +0.40 pp [-0.03; +0.83] p 6.4e-02 10/20 | plasticity U - V: -3.02 pp [-3.68; -2.35] p 1.3e-08 0/20 | M - U (F12 replica): -0.42 pp [-1.03; +0.19] p 1.7e-01 7/20 | M - V: -3.43 pp [-4.53; -2.34] p 2.8e-06 0/20
    mean ret T1: magnitude 0.3155  uniform 0.2605  random 0.2548  vanilla 0.1485
```

APLICAÇÃO: 5/5 pares confirmados (limiar 4 de 5). Seleção M - R +3,62 a +6,07 pp de retenção T1, 20/20 seeds a
favor em cada par, p_Holm <= 8,8e-6: a linha BERT-soft da Tabela 1 passa a ter os três termos na mesma run e a
soma bate M - V par a par (banking +10,60 pp = plasticidade +7,25, forma -0,52, seleção +3,87). A forma R - U é
nula ou levemente negativa (-0,40 a -0,75 pp, 3 a 6/20): neste host o aleatório soft não ajuda, ao contrário do
LM-410M. A plasticidade U - V (+4,88 a +11,20 pp) é a maior parcela, com custo de aquisição de 0,0 a 6,2 pp na T2.
