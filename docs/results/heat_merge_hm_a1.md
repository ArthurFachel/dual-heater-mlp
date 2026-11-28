# Heat na consolidação do LoRA (caminho B): HM e emenda A1, Qwen2.5-1.5B

Dois confirmatórios pré-registrados, CLINC150 10 domínios, r = 16, alpha = 16, fp32,
`--slow-strength 3.0 --plasticity-budget 0.5 --target-plasticity 0.85`.
Sinal exato bicaudal sobre 15 diferenças pareadas por seed, Holm sobre 3.

| teste | protocolo (congelado) | banda | seeds válidas | parede | veredito |
|---|---|---|---|---|---|
| HM | `goals/protocol_heat_merge.md` @ 58327af | 27_ | 15/15 | 494,4 min (27/11 12:09 a 20:23) | P1, P2, P3 confirmados |
| HM-A1 | `goals/protocol_heat_merge_a1.md` @ d4f2fdf | 28_ | 15/15 | 395,3 min (27/11 20:37 a 28/11 03:12) | Q1, Q2, Q3 confirmados |

Leitura curta:

- HM: `merge_heat` esquece menos que reter a mesma fração uniforme (P1, −2,41 pp, 12/15, Holm 0,035)
  e que os mesmos fatores em linhas aleatórias (P2, −3,87 pp, 15/15), e bate o `exact` em FAA
  (P3, +4,06 pp, 15/15). O ganho sobre o `exact` é aquisição (forgetting −0,74 pp, 8/15).
- A1: `merge_heat` bate o LoRA-FA pareado na mesma seed (Q1 FAA +6,27 pp, 14/15; Q2 forgetting
  −3,85 pp, 13/15) e o trimming por magnitude do delta com a mesma fração retida (Q3 −5,96 pp, 15/15).
  `merge_magnitude` não se separa do LoRA-FA.

Limitações declaradas: um host de classificação e um modelo; banco dos `merge_*` cresce até
rank 144 contra r = 16 do LoRA-FA (LoRA-FA de rank igual não testado); `merge_magnitude` é duro
(0/1) e `merge_heat` suave, então Q3 compara critério e forma juntos; vizinhos (MagMax, TIES,
O-LoRA, InfLoRA) fora. Followups: `dual-heat-direcoes/followups/HM_heat_merge_1p5b.txt` e
`HM-A1_lorafa_magnitude.txt`.

## Saída literal: `python scripts/analyze_heat_merge.py results/heat_merge`

```
raiz: results/heat_merge  seeds encontradas: 15
  seed 27000003 [NVIDIA GeForce GTX 1080 Ti] commit 58327af5: OK
  seed 27025014 [NVIDIA GeForce GTX 1080 Ti] commit 58327af5: OK
  seed 27050025 [NVIDIA TITAN Xp] commit 58327af5: OK
  seed 27075036 [NVIDIA GeForce GTX 1080 Ti] commit 58327af5: OK
  seed 27100047 [NVIDIA GeForce GTX 1080 Ti] commit 58327af5: OK
  seed 27125058 [NVIDIA TITAN Xp] commit 58327af5: OK
  seed 27150069 [NVIDIA GeForce GTX 1080 Ti] commit 58327af5: OK
  seed 27175080 [NVIDIA GeForce GTX 1080 Ti] commit 58327af5: OK
  seed 27200091 [NVIDIA TITAN Xp] commit 58327af5: OK
  seed 27225102 [NVIDIA GeForce GTX 1080 Ti] commit 58327af5: OK
  seed 27250113 [NVIDIA GeForce GTX 1080 Ti] commit 58327af5: OK
  seed 27275124 [NVIDIA TITAN Xp] commit 58327af5: OK
  seed 27300135 [NVIDIA GeForce GTX 1080 Ti] commit 58327af5: OK
  seed 27325146 [NVIDIA GeForce GTX 1080 Ti] commit 58327af5: OK
  seed 27350157 [NVIDIA TITAN Xp] commit 72641a68: OK
seeds validas: 15

medias por braco (FAA | forgetting | BWT | retencao media | seg)
  vanilla        0.6737 | 0.3267 | -0.3267 |   -    | 698
  exact          0.7246 | 0.2205 | -0.2204 |   -    | 1002
  merge_full     0.7091 | 0.2796 | -0.2794 | 1.0000 | 772
  merge_uniform  0.7445 | 0.2372 | -0.2370 | 0.8500 | 772
  merge_heat     0.7652 | 0.2131 | -0.2127 | 0.8500 | 997
  merge_random   0.7320 | 0.2518 | -0.2514 | 0.8500 | 999

PRIMARIO: sinal exato bicaudal, Holm sobre 3
  P1 merge_heat - merge_uniform [average_forgetting]: media -0.0241 IC95 t [-0.0380; -0.0102] a favor 12/15 p 0.03516 p_Holm 0.03516 -> CONFIRMADO
  P2 merge_heat - merge_random [average_forgetting]: media -0.0387 IC95 t [-0.0519; -0.0254] a favor 15/15 p 6.104e-05 p_Holm 0.0001831 -> CONFIRMADO
  P3 merge_heat - exact [final_average_accuracy]: media +0.0406 IC95 t [+0.0232; +0.0580] a favor 15/15 p 6.104e-05 p_Holm 0.0001831 -> CONFIRMADO

SECUNDARIOS (descritivos, sem correcao)
  merge_heat - vanilla [final_average_accuracy]: +0.0915 [+0.0756; +0.1073] a favor 15/15 p 6.104e-05
  merge_heat - vanilla [average_forgetting]: -0.1136 [-0.1307; -0.0966] a favor 15/15 p 6.104e-05
  merge_full - vanilla [final_average_accuracy]: +0.0353 [+0.0138; +0.0569] a favor 13/15 p 0.007385
  merge_full - vanilla [average_forgetting]: -0.0471 [-0.0712; -0.0230] a favor 13/15 p 0.007385
  merge_uniform - merge_full [average_forgetting]: -0.0424 [-0.0749; -0.0099] a favor 12/15 p 0.03516
  merge_heat - exact [average_forgetting]: -0.0074 [-0.0275; +0.0128] a favor 8/15 p 1
  merge_heat - merge_uniform [final_average_accuracy]: +0.0207 [+0.0081; +0.0333] a favor 12/15 p 0.03516
  merge_heat - merge_random [final_average_accuracy]: +0.0332 [+0.0215; +0.0450] a favor 15/15 p 6.104e-05

PARADA (§E): FAA merge_heat 0.7652 vs vanilla 0.6737 -> nao dispara
```

## Saída literal: `python scripts/analyze_heat_merge_a1.py results/heat_merge_a1`

```
raiz: results/heat_merge_a1  seeds encontradas: 15
  seed 28000003 [NVIDIA GeForce GTX 1080 Ti] commit d4f2fdf6: OK
  seed 28025014 [NVIDIA GeForce GTX 1080 Ti] commit d4f2fdf6: OK
  seed 28050025 [NVIDIA TITAN Xp] commit d4f2fdf6: OK
  seed 28075036 [NVIDIA GeForce GTX 1080 Ti] commit d4f2fdf6: OK
  seed 28100047 [NVIDIA GeForce GTX 1080 Ti] commit d4f2fdf6: OK
  seed 28125058 [NVIDIA TITAN Xp] commit d4f2fdf6: OK
  seed 28150069 [NVIDIA GeForce GTX 1080 Ti] commit d4f2fdf6: OK
  seed 28175080 [NVIDIA GeForce GTX 1080 Ti] commit d4f2fdf6: OK
  seed 28200091 [NVIDIA TITAN Xp] commit d4f2fdf6: OK
  seed 28225102 [NVIDIA GeForce GTX 1080 Ti] commit d4f2fdf6: OK
  seed 28250113 [NVIDIA GeForce GTX 1080 Ti] commit d4f2fdf6: OK
  seed 28275124 [NVIDIA TITAN Xp] commit d4f2fdf6: OK
  seed 28300135 [NVIDIA GeForce GTX 1080 Ti] commit d4f2fdf6: OK
  seed 28325146 [NVIDIA GeForce GTX 1080 Ti] commit d4f2fdf6: OK
  seed 28350157 [NVIDIA TITAN Xp] commit d4f2fdf6: OK
seeds validas: 15

medias por braco (FAA | forgetting | BWT | retencao media | seg)
  vanilla        0.6727 | 0.3269 | -0.3269 |   -    | 700
  exact          0.7244 | 0.2217 | -0.2214 |   -    | 1001
  frozen_a_control 0.7079 | 0.2453 | -0.2448 |   -    | 689
  merge_heat     0.7706 | 0.2068 | -0.2065 | 0.8500 | 998
  merge_magnitude 0.7206 | 0.2664 | -0.2661 | 0.8501 | 775

PRIMARIO: sinal exato bicaudal, Holm sobre 3
  Q1 merge_heat - frozen_a_control [final_average_accuracy]: media +0.0627 IC95 t [+0.0406; +0.0848] a favor 14/15 p 0.0009766 p_Holm 0.001953 -> CONFIRMADO
  Q2 merge_heat - frozen_a_control [average_forgetting]: media -0.0385 IC95 t [-0.0627; -0.0142] a favor 13/15 p 0.007385 p_Holm 0.007385 -> CONFIRMADO
  Q3 merge_heat - merge_magnitude [average_forgetting]: media -0.0596 IC95 t [-0.0758; -0.0434] a favor 15/15 p 6.104e-05 p_Holm 0.0001831 -> CONFIRMADO

SECUNDARIOS (descritivos, sem correcao)
  merge_heat - merge_magnitude [final_average_accuracy]: +0.0501 [+0.0349; +0.0652] a favor 15/15 p 6.104e-05
  merge_magnitude - frozen_a_control [final_average_accuracy]: +0.0126 [-0.0168; +0.0420] a favor 10/15 p 0.3018
  merge_magnitude - frozen_a_control [average_forgetting]: +0.0211 [-0.0104; +0.0526] a favor 6/15 p 0.6072
  merge_heat - exact [final_average_accuracy]: +0.0462 [+0.0263; +0.0662] a favor 13/15 p 0.007385
  merge_heat - vanilla [final_average_accuracy]: +0.0979 [+0.0807; +0.1152] a favor 15/15 p 6.104e-05
  frozen_a_control - vanilla [final_average_accuracy]: +0.0352 [+0.0137; +0.0568] a favor 12/15 p 0.03516
  exact - frozen_a_control [average_forgetting]: -0.0237 [-0.0357; -0.0116] a favor 13/15 p 0.007385

PARADA (§E): FAA merge_heat 0.7706 vs vanilla 0.6727 -> nao dispara
```
