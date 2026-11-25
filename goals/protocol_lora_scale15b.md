# Protocolo: escala de 1.5B do SlowHeat-em-LoRA (o que funciona + o melhor ponto do cru)

> Pré-registro. Escrito **antes** de qualquer seed desta família.
> **ESTADO: CONGELADO em 24/11/2026, antes da primeira seed.**
> Autorização explícita do usuário registrada em 24/11/2026: venue Lab,
> começando pelo seed de calibração de custo. Nenhuma seed da banda executada.

## A. Pergunta

Dois testes de escala no mesmo host, mesma banda de seeds, mesmo stream de dados,
`Qwen/Qwen2.5-1.5B`:

1. **O mecanismo que funciona sobrevive de 0.5B para 1.5B?** O braço que congela
   `A` (LoRA-FA) é o único com resultado positivo no host LoRA. Em 0.5B o desfecho
   registrado foi (a): o ganho é do LoRA-FA e o SlowHeat em LoRA é nulo.
2. **O melhor ponto da varredura de rank sobrevive?** Em 0.5B o melhor ponto do
   lora cru foi o braço `rank` em r = 16: Δforgetting −0,0230, o único ponto do
   eixo com sinal favorável.

## B. O que já está medido (0.5B) e não se reabre aqui

- Seção 5.4 do manuscrito: mascarar as linhas de `B` não acrescenta nada sobre só
  congelar `A`, e quase dobra o tempo por seed (611 s contra 336 s).
- Varredura de rank (30 seeds, 24/11): nula em r = 16, 32 e 64 nos dois braços crus.
  Melhor ponto `rank` r = 16: −0,0230 [−0,0588, +0,0128], sinais 5/10, p = 1,00,
  p_Holm = 1,00. Nada significativo em nenhum rank.
- O efeito do braço `rank` encolhe monotonicamente com o rank (−0,0230 / −0,0104 /
  −0,0031), que é a forma prevista pela sonda de mecanismo.

## C. Hipóteses declaradas

- **H1 (frozen).** Em 1.5B o ganho continua sendo do LoRA-FA: `frozen_a_control −
  vanilla` ≤ 0 é falso, o que se espera é esse contraste positivo e o
  `exact − frozen_a_control` ≤ 0, repetindo o desfecho (a) de 0.5B.
- **H2 (cru).** O contraste `rank − lr_control` continua ≤ 0 em 1.5B, como em 0.5B.
- Hipótese nula em ambos: os contrastes pareados se distribuem simetricamente em
  torno de zero.

## D. Falsificadores declarados antes da run

- **Se `exact − frozen_a_control` > 0 com IC 95% excluindo zero em 1.5B**, o SlowHeat
  em LoRA tem regime dependente do tamanho do modelo e a conclusão de 0.5B não
  generaliza. Isso reabre a linha de mecanismo.
- **Se `rank − lr_control` > 0 com IC 95% excluindo zero em 1.5B**, idem para o braço cru.

O inverso também é resultado: os três contrastes ≤ 0 em 1.5B fecha a linha para esse
tamanho também, e a escala vira limitação declarada em vez de promessa.

## E. Decisões congeladas

| # | Decisão | Valor |
|---|---|---|
| B1 | Modelo | `Qwen/Qwen2.5-1.5B`, `--model` pinado e conferido no manifesto |
| B2 | Braços | `vanilla`, `frozen_a_control`, `exact`, `lr_control`, `rank` — exatamente cinco |
| B3 | rank / alpha | `16` / `16.0` (scaling = alpha/r = 1,0) |
| B4 | Pareamento do cru | `rank` ↔ `lr_control` por `E_sup`: `--target-plasticity 0.85` no mascarado, `--learning-rate-scale 0.85` no controle |
| B5 | Pareamento do frozen | `frozen_a_control` ↔ `exact` por capacidade nominal (ambos congelam `A`), como no D5 de `protocol_exact_decomposition.md`; **não** se pareia por `E` |
| B6 | Endpoint primário | `average_forgetting` nos três contrastes pareados |
| B7 | Endpoint secundário | FAA no mesmo contraste; nunca promovido |
| B8 | Teste | sinal exato bicaudal sobre as 10 diferenças pareadas |
| B9 | Correção | Holm sobre a família declarada (3 contrastes) |
| B10 | Precisão | fp32. fp16 é rejeitado pelo runner (underflow na importância) |
| B11 | Seeds | banda `24_`, 10 seeds, verificada livre (0 dirs, 0 literais no repo) |
| B12 | Custo | entra medido num seed de calibração antes das 10 (regra do projeto) |
| B13 | Gate do par congelado | `--gate-exempt frozen_a_control exact` com `--gate-exempt-reason` declarado no lançador: o gate de `|ΔE_sup| < 0,01` julga só o braço cru (`rank` ↔ `lr_control`), como o B4 exige |

Os três contrastes: `frozen_a_control − vanilla`, `exact − frozen_a_control`,
`rank − lr_control`.

**Gate (B13).** O agregador publica `E_sup` para todo braço e compara com o
`lr_control`; sem exceção declarada ele imprime `GATE FALHOU` para
`frozen_a_control` e `exact` em toda seed, porque o B5 pareia esse par por
capacidade e não por `E`. A partir de 25/11 o orquestrador aceita
`--gate-exempt ARM...` com `--gate-exempt-reason` obrigatório: o braço isento é
registrado com `passed: null` e o motivo em `sweep.json`, e não derruba o gate.
Guarda: só braços que congelam `A` podem ser isentos (isentar um braço de
máscara esconderia exatamente o defeito que o gate existe para pegar), e a
validação roda antes de qualquer job. A isenção é uma declaração do protocolo,
não um ajuste depois de ver o resultado.

## F. Seeds

Banda `24_`, prefixo verificado livre em 24/11 (nenhum dir `seed_24*`, nenhum
literal `24_xxx_xxx` no repo):

```text
24_000_003, 24_025_014, 24_050_025, 24_075_036, 24_100_047,
24_125_058, 24_150_069, 24_175_080, 24_200_091, 24_250_099
```

Reservadas e proibidas aqui: LoRA confirmatória (700001–925097), Split-MNIST
(2_000_003+), bandas `1_` a `23_`, exploratória (múltiplos de 11) e a banda `10_`
da varredura de rank.

## G. Custo

**Medido num seed de calibração antes das 10 seeds da banda**, e lido do log. Custo
por analogia já errou 4,7× neste projeto.

Calibração congelada: **seed 998, fora da banda**, settings reais (10 tarefas,
50/20 por classe, 3 épocas, batch 8, max-length 48), 5 braços, cartão 0, via o
orquestrador (`--output results/calib_15b`), para exercitar o mesmo caminho do run
real inclusive o gate. O resultado dessa seed **não entra na análise**: é medição de
custo e de fumaça, e o manifesto dela dirá `exploratory_single_seed`.

Âncoras medidas:

- 0.5B, host LoRA, 4 braços, settings reais: 347 s (`vanilla`), 715–749 s
  (mascarados) por seed; 30 seeds em 3 cartões = 7,5 h de GPU.
- 1.5B, host fine-tune (Kaggle, 19/11): 1.144 s (`reduced_lr`), 1.174 s
  (`vanilla`), 1.977 s (`hard_b0.75`) por seed. **Host diferente, não serve como
  estimativa do host LoRA.**
- 1.5B, host LoRA, smoke de 24/11 (2 tarefas, 1 época, 4 amostras/tarefa): 38 s
  totais e pico de 6.277 MiB. Serve de checagem de memória e de fumaça, **não** de custo.

Estimativa de referência para o planejamento, a ser substituída pela medição:
5 braços × 10 seeds em 3 cartões. Se um seed de 5 braços em 1.5B custar ~1,5 a 2,5 h,
a família inteira é 15 a 25 h de GPU, o que são ~5 a 9 h de parede nos 3 cartões do Lab.

**MEDIÇÃO (seed 998, 24/11, substitui a estimativa acima).** 67,3 min por seed de 5
braços numa GTX 1080 Ti, pico de 7,6 a 7,8 GB. Para as 10 seeds da banda `24_`:
~11,2 h de GPU, ~3,7 h de parede em 3 cartões (extrapolação linear de uma seed).
Custo por braço (s): `vanilla` 645, `frozen_a_control` 638, `exact` 950,
`lr_control` 646, `rank` 1063.

## H. Pré-condições verificadas antes do disparo

1. `--model` ligado ao `RunConfig` no runner e encaminhado pelo orquestrador, com
   teste. **Antes desse patch não existia flag de modelo: um run "1.5B" treinava o
   default de 0.5B em silêncio.** 74 testes verdes;
2. `Qwen/Qwen2.5-1.5B` no cache do Lab (2,9 GB), `model_name` conferido no
   manifesto do smoke;
3. 1.5B no host LoRA cabe num cartão de 11 GB: pico medido 6.277 MiB;
4. gate de pareamento do braço cru passou no smoke: `E_sup` 0,8524 (`rank`) contra
   0,8500 (`lr_control`), |Δ| 0,0024 < 0,01;
5. `frozen_a_control` mediu `E_sup` 0,6240 em 1.5B, contra a constante
   `FROZEN_A_LR_SCALE` = 0,6224 medida em 0.5B: a razão do `A` transferiu de tamanho
   de modelo. O controle do braço cru não usa esse número, usa 0,85;
6. a banda `24_` não colide com nenhum dir `seed_*` nem literal numérico do repo;
7. o lançador declara a isenção do par congelado (`--gate-exempt frozen_a_control
   exact --gate-exempt-reason ...`), com testes cobrindo a isenção, a recusa de
   isentar um braço sem congelamento de `A` e a exigência do motivo declarado.

## I. Análise

Por seed, pareado: `frozen_a_control − vanilla`, `exact − frozen_a_control`,
`rank − lr_control`, em `average_forgetting` (primário) e FAA (secundário). Média,
IC 95%, contagem de sinais e p de sinal exato por contraste; Holm sobre os três.
Relatar também `E_sup` e `wall_clock_seconds` por braço, e o pico de memória.

## J. O que fecha a linha

Os três contrastes ≤ 0 em 1.5B com IC incluindo zero fecha a linha do host LoRA em
1.5B. Resultado negativo não é reescrito depois de visto.

## K. Emendas

| data | emenda | antes da 1ª seed? |
|---|---|---|
| 24/11/2026 | criação do rascunho, não congelado. Nenhuma seed executada. | sim |
| 24/11/2026 | **Congelado.** Venue Lab autorizado. `--model` ligado ao `RunConfig`
e encaminhado pelo orquestrador (antes disso um run "1.5B" treinava o default de
0.5B em silêncio); 1.5B já no cache do Lab; pico de 6277 MiB medido num cartão de
11 GB; gate do braço cru medido em |ΔE_sup| 0,0024; banda `24_` verificada livre;
seed 998 fixada como calibração fora da banda. | sim — nenhuma seed da banda executada |
| 25/11/2026 | **Emenda do gate (B13).** O orquestrador ganhou `--gate-exempt` (com `--gate-exempt-reason` obrigatório), que registra o par congelado como isento de `E` em vez de acusá-lo: o B5 o pareia por capacidade, e o gate genérico não conhece a exceção. Guarda: só braços que congelam `A` podem ser isentos, validado antes de qualquer job e coberto por teste. No mesmo passo, a estimativa de custo da seção G foi substituída pela medição da calibração (seed 998), como o próprio G previa. | sim — nenhuma seed da banda `24_` executada |
