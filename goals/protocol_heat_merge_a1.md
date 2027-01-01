# Emenda A1 ao caminho B: LoRA-FA pareado e merge por magnitude (Qwen2.5-1.5B)

> Pré-registro. Emenda de `goals/protocol_heat_merge.md` (HM). Escrita ANTES de
> qualquer seed da banda `28_`. Não altera nada do HM: o HM fica lido como foi
> congelado (58327af).
> ESTADO: CONGELADO em 27/11/2026, depois da calibração (seed 998, fora da banda)
> e antes da primeira seed da banda 28_. Nada acima de §H mudou depois da
> calibração; §H.1 traz os números medidos.
> Pedido do Fachel em 27/11/2026 ("em comparação com o LoRA-FA, o merge_heat
> ganha?" e depois "Sim" para a emenda proposta).

## A. Por que

O HM confirmou P1, P2 e P3, mas a comparação com o LoRA-FA só existe entre
bandas, sem pareamento: merge_heat (HM, n = 14) 0,768 de FAA contra LoRA-FA
0,713 (S15, n = 10) e 0,703 (SR15 r = 16, n = 15). Vanilla e exact batem entre
as bandas, mas uma comparação entre bandas não é um teste. Faltam dois
contrastes que um revisor vai pedir:

1. merge_heat contra o LoRA-FA (`frozen_a_control`), pareado na mesma seed e
   no mesmo cartão;
2. merge_heat contra o vizinho de merging por magnitude (TIES/MagMax): a mesma
   estrutura de banco, a mesma fração retida, mas linhas escolhidas pela norma
   do próprio delta em vez do heat das tarefas anteriores.

## B. Braço novo: `merge_magnitude`

Treina igual aos `merge_*` (LoRA completo por tarefa, banco congelado de baixo
rank). Na fronteira, cada módulo mantém as `round(E * linhas)` linhas de saída
do delta pronto com maior `||Delta_i||` e descarta as outras (fator 1 ou 0).
Não usa heat. Retém 1,0 na fronteira 0, como os outros `merge_*` (o alvo só é
resolvido depois da primeira consolidação). É o análogo por linha do trimming
do TIES/MagMax. Não há eleição de sinal: o merge é sequencial, um delta por vez.

Diferença declarada de forma: `merge_magnitude` é duro (0/1); `merge_heat` é
suave (fator contínuo com orçamento). Os dois retêm a mesma fração do delta
(V2). Uma versão suave por magnitude fica fora desta emenda.

Código: `dual_heater/lora_slowheat.py` (MERGE_METHODS), 3 testes novos em
`tests/test_lora_merge.py` (19 no total), 3/3 mutações mortas.

## C. Braços (r = 16, alpha = 16, fp32, Qwen2.5-1.5B, CLINC150, 10 domínios)

`vanilla`, `exact`, `frozen_a_control`, `merge_heat`, `merge_magnitude`.
Hiperparâmetros idênticos ao HM: `--slow-strength 3.0 --plasticity-budget 0.5
--target-plasticity 0.85`. `frozen_a_control` sem escala de lr (como no SR15).

## D. Primários

Convenção de sinal do HM: diferença crua `braço1 − braço2`; forgetting
negativo = favorável; FAA positivo = favorável.

- Q1: `merge_heat − frozen_a_control` em FAA > 0.
- Q2: `merge_heat − frozen_a_control` em `average_forgetting` < 0.
- Q3: `merge_heat − merge_magnitude` em `average_forgetting` < 0.

Sinal exato bicaudal sobre as 15 diferenças pareadas, Holm sobre 3.
Confirmado = favorável e p_Holm < 0,05. Análise: `scripts/analyze_heat_merge_a1.py`
(validada em manifests sintéticos, inclusive seed inválida por V3).

## E. Falsificadores e leitura

- Q1 e Q2 não confirmados: o merge_heat não ganha do LoRA-FA pareado; a
  comparação entre bandas do HM era artefato de banda. Reportar como tal.
- Q3 não confirmado: o heat não supera escolher linhas pela magnitude do
  delta. O ganho do caminho B passa a ser "trimming na consolidação", não heat.
- Parada (§5.3 do plano): merge_heat abaixo do vanilla em FAA média encerra.

## F. Secundários (descritivos)

`merge_heat − merge_magnitude` em FAA; `merge_magnitude − frozen_a_control`
(FAA e forgetting); `merge_heat − exact` em FAA (replicação do P3 do HM);
`merge_heat − vanilla` e `frozen_a_control − vanilla` em FAA;
`exact − frozen_a_control` em forgetting (replicação do S15/SR15).

## G. Validade

- V1: os 5 braços de cada seed no mesmo processo e cartão.
- V2: `|merge_retained_mean − 0,85| <= 0,01` e retenção 1,0 na fronteira 0
  em `merge_heat` e `merge_magnitude`.
- V3: calibração resolvida em toda fronteira >= 1 desses dois braços.

## H. Calibração (seed 998, fora da banda)

Braços `frozen_a_control` e `merge_magnitude` na GPU 0 (1080 Ti).
`frozen_a_control` tem que reproduzir o C15 seed 998 (FAA 0,65467,
forgetting 0,31037, `dh-scale15b/results/calib_15b`) a menos de 1e-6, ou a banda
espera explicação. O C15 passou `--learning-rate-scale 0.85`, mas
`resolve_effective_lr` só escala o `lr_control` (verificado no código), então o
`frozen_a_control` treinou com a lr cheia nos dois casos. `merge_magnitude`:
V2/V3 e custo.

### H.1 Calibração medida (seed 998, 1080 Ti, commit 72641a6, 20:12 a ~20:35)

- Deriva: frozen_a_control idêntico ao C15 seed 998 (diferença 0,0 em FAA e
  em forgetting). Banda liberada.
- V2 merge_magnitude: retenção 1,0 na fronteira 0 e 0,8501 nas fronteiras 1 a
  9 (arredondamento das contagens de linha), média 0,85009. V3: resolvida em
  toda fronteira.
- Custo: frozen_a_control 638 s, merge_magnitude 724 s.
- Números da seed 998 fora de qualquer teste.

## I. Seeds, custo, placas

- Banda `28_`: 28.000.003 a 28.350.157, passo 25.011, 15 seeds (sem uso em
  nenhum manifest dos `dh-*`, verificado por grep).
- Custo medido no HM: vanilla ~690 s, exact ~1000 s, merge_heat ~1000 s;
  frozen_a_control ~640 s (C15), merge_magnitude ~770 s (estimado = merge_full).
  ~68 min por seed, 5 rodadas em 3 cartões, ~6 h de parede.
- Uma seed inteira por cartão em pool rolante; modelo do cartão no manifesto.

## J. Limitações

- Mesma lista do HM §K (um host de classificação, um modelo).
- O banco do `merge_*` cresce até rank 144 e o LoRA-FA fica em rank 16. O HM
  mostrou `merge_full` ~ LoRA-FA em FAA entre bandas, mas um LoRA-FA de rank
  igual ao banco final não está nesta emenda.
