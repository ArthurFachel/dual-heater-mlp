# Protocolo congelado — varredura de rank do SlowHeat-em-LoRA (braço cru)

> Pré-registro. Escrito **antes** de qualquer seed desta família.
> **ESTADO: RASCUNHO — NÃO CONGELADO. Nenhuma seed executada.**
> Requer autorização explícita do usuário antes do disparo (regra da casa).

---

## A. O que motiva

Proposta do orientador, via Fachel: **aumentar o rank do LoRA para testar se o
heat sobrevive e se a seleção dele funciona.** No lora cru, isto é, sem congelar
`A` — os braços `exact` e `frozen_a_control` ficam de fora por instrução dele.

O material existente não responde isso. `docs/lora/lora_slowheat_mechanisms.md`
mede `rank`, `leak` e `slice` **num único rank** (r = 16), todos abaixo do
`vanilla` e nenhum significativo. A seção 4.5 do manuscrito compara cinco braços
com e sem `E` pareado, também em r = 16. Nada mediu se aquele negativo é
**limitado por rank**.

Uma sonda de mecanismo (CPU, sem treino, `probe_rank_leak.py`) já dá o número
que motiva este protocolo. Ela aplica a máscara dura revertendo o parâmetro (teto
de proteção), mede a deriva da saída protegida sobre a não protegida entre o fim
da tarefa 1 e o fim da tarefa 2, e usa como controle positivo o `A` congelado:

| rank | `out_cru` (A treinável) | `out_frozenA` (controle) | `rank_cru` | `leak_cru` |
|---:|---:|---:|---:|---:|
| 8 | 0,7726 | 0,0000 | 1,0023 | 0,0000 |
| 16 | 0,8471 | 0,0000 | 0,9770 | 0,0000 |
| 32 | 0,9391 | 0,0000 | 0,9724 | 0,0000 |
| 64 | **1,0010** | 0,0000 | 1,0109 | 0,0000 |

(razão 0 = protege tudo; 1 = não protege nada)

O controle positivo em 0,0000 valida a medida. No cru a proteção por saída é
artefato de rank baixo e morre em r = 64. O braço `rank` congela o componente
exato (deriva do componente = 0,0000 em todos os ranks) mas isso nunca chega à
saída. O braço `leak` colapsa 100% em todos os ranks (`leak_collapse_fraction` =
1,000, `dense_fraction` = 1,000) e vira "congela `A`" com custo extra.

Fontes: `/mnt/B-SSD/fachel/probe_rank_leak.py` e `.out.json`.

## B. Pergunta

**O negativo do SlowHeat-em-LoRA depende do rank?** Isto é: `rank` e `leak`
contra um controle uniforme pareado em plasticidade pioram, empatam ou melhoram
conforme `r` sobe de 16 para 64?

## C. Hipótese declarada antes da run

O efeito protetor da máscara é limitado pela **geometria do subespaço
compartilhado `A`**, não pela resolução da seleção. Consequência testável: o
contraste (tratamento − `lr_control`), pareado em `E`, **não cresce com `r`** e
deve encolher, aproximando-se de zero em r = 64 — o mesmo sentido que a sonda
mediu.

Hipótese nula: os contrastes pareados se distribuem simetricamente em torno de
zero em todos os ranks.

## D. Falsificador declarado antes da run

**Se em r = 64 o contraste (tratamento − `lr_control`) for positivo com IC 95%
excluindo zero, em `rank` ou em `leak`, a explicação geométrica está errada** e
o mecanismo tem regime dependente de rank. Isso reabre a linha de mecanismo, que
o `plano_metodo_lora.md` §3 deu por fechada.

O inverso também é resultado: contraste ≤ 0 em r = 64 fecha a linha pelo
critério §J.

## E. Decisões congeladas

| # | Decisão | Valor |
|---|---|---|
| B1 | Braços | `vanilla`, `rank`, `leak`, `lr_control` — exatamente quatro |
| B2 | Ranks | `16, 32, 64`, com `alpha = r` (scaling = alpha/r = 1,0 constante) |
| B3 | Seeds | banda nova, 10, em `experiments/qwen_lora_slowheat.py` |
| B4 | Endpoint primário | `average_forgetting`, contraste pareado por rank contra `lr_control` |
| B5 | Endpoint secundário | FAA no mesmo contraste; nunca promovido |
| B6 | Teste | sinal exato bicaudal sobre as 10 diferenças pareadas, por rank |
| B7 | Correção | Holm sobre a família declarada (2 tratamentos x 3 ranks = 6) |
| B8 | Leitura principal | a **interação com rank** (descritiva, sem teste formal: n=10 por ponto não dá potência para interação) |
| B9 | Critério de parada | contraste ≤ 0 em r = 64 nos dois braços encerra a linha de mecanismo LoRA |

### Desvio declarado da regra §5 do `plano_metodo_lora.md`

A §5 exige, para teste novo nesta linha, os braços `vanilla`, `lr_control`,
`exact` e o novo, **todos pareados em E**. Este protocolo **omite o `exact`**,
por instrução explícita do usuário (testar no lora cru). Não é uma proposta de
mecanismo novo: é varredura de hiperparâmetro de braços já existentes e já
medidos, e o `exact` é justamente o braço que a sonda mostrou ser o único com
proteção exata — medi-lo de novo em r > 16 responderia à pergunta arquivada do
QB-2, não a esta. O desvio fica registrado aqui, antes da primeira seed.

## F. Seeds

Banda nova, prefixo `10_`, verificado livre: os prefixos já usados no código e em
`results/` são 1_, 2_, 3_, 4_, 5_, 6_, 7_, 8_, 9_, 11 (exploratória `11*k`),
12_, 13_, 23_ e alguns singles. `10_` não aparece em nenhum.

```text
10_000_003, 10_025_011, 10_050_017, 10_075_037, 10_100_043,
10_125_059, 10_150_061, 10_175_087, 10_200_089, 10_225_097
```

Reservadas e portanto proibidas aqui: confirmatória de LoRA (700001–925097),
Split-MNIST (2_000_003+), bandas 7_/8_/9_/9_500_, exploratória (múltiplos de 11),
`exact` (5_000_003+), plasticidade pareada (6_000_003+), 12_100_063+, QB-2
(1_000_003+, nunca usada), long_sequence (1100–1304).

Disjunção verificada mecanicamente por teste, contra todos os artefatos em
`results/` e contra todas as tuplas `*_SEEDS` do repositório, antes da primeira
seed.

## G. Pareamento de plasticidade por rank

`E` depende do rank, então **o `lr_control` de cada rank tem a sua própria
escala, medida, não estimada.**

1. **Calibração** (1 seed, fora da banda): para cada rank, rodar
   `vanilla`, `rank`, `leak` com `slow_strength = 3.0` e
   `plasticity_budget = 0.5` (os valores do host LoRA). Ler `surface_plasticity`
   de cada braço no manifesto.
2. Se `E_rank` e `E_leak` no mesmo rank diferirem em mais de 0,01, ou os dois
   tratamentos viram **duas famílias separadas** (cada uma com seu
   `lr_control` pareado), ou `leak` sai — decisão tomada **com o número medido,
   antes da primeira seed da banda**, e registrada na tabela M.
3. **Confirmatório**: `--learning-rate-scale` = o `E` medido, por rank.

Gate de integridade em cada seed: `|E_tratamento − E_lr_control| < 0,01`. Gate
que falha invalida a seed; ela é re-rodada com a mesma seed, e o fato é
reportado (seção 3.2 do manuscrito).

## H. Verificação obrigatória antes da run

1. suíte LoRA verde no worktree;
2. `--learning-rate-scale` encaminhado pelo orquestrador — hoje **não é**
   (ver seção L); precisa de patch com teste antes da calibração;
3. o escalonamento de rank respeita a ordem do CUDA do motoz
   (`CUDA_DEVICE_ORDER=PCI_BUS_ID`) e uma seed inteira fica **no mesmo modelo de
   card**; seeds de modelos diferentes não são comparáveis (~1 p.p. de
   diferença medida no projeto);
4. parâmetros treináveis por rank reportados na tabela (verificação, não
   resultado);
5. as seeds de F nunca rodaram com nenhum braço de LoRA.

## I. Análise declarada

```text
para cada rank K, para cada tratamento T em {rank, leak}:
    d_s = forgetting(T em r=K, s) − forgetting(lr_control em r=K, s)
    teste: sinal exato bicaudal sobre {d_s}; Holm sobre a família de 6
leitura principal: d(T, K) como função de K, contra a previsão crescente-zero de C
```

Sem análise intermediária, sem parada antecipada, sem inspeção seed a seed
antes das 10 de um rank terminarem, e sem trocar o endpoint depois de ver.

## J. Critério de parada

Se em r = 64 nenhum dos dois tratamentos ficar acima do `lr_control`, a linha de
mecanismo LoRA encerra e o resultado entra na seção de negativos como
caracterização (fechando o que o `plano_metodo_lora.md` §6 deixou aberto). Não
há segunda rodada de tuning, e não há quinto mecanismo.

## K. Custo

**A medir na calibração, antes de disparar as 10 seeds.** Estimativa por
analogia já errou 4,7× neste projeto; custo entra medido ou não entra. Âncora
conhecida: em r = 16 o host LoRA custa ~336 s (`vanilla`) a ~611 s (mascarado)
por seed. r = 64 tem ~4x os parâmetros de adaptador.

## L. O que este protocolo NÃO decide, e o que ele encosta

- **`goals/protocol_lora_rank_matched.md` (QB-2) está ARQUIVADO** e não é este
  experimento. Lá a pergunta era capacidade pareada (`exact` r=26 contra
  `vanilla` r=16) e o motivo do arquivamento foi o braço de tratamento ter
  morrido. Aqui a pergunta é a varredura do efeito com `r`, com controle
  uniforme pareado.
- **O `plano_metodo_lora.md` §3 rejeita o Caminho A** (novo mecanismo
  SlowHeat-em-LoRA) e a §6 condiciona o fechamento da linha ao resultado da
  ablação de critério. Este protocolo **não é** a ablação de critério, e não a
  substitui. Ele responde uma terceira pergunta que ninguém mediu: o negativo é
  limitado por rank.
- **O que ele não decide:** se o SlowHeat funciona em geral. Mede um host
  (Qwen-LoRA/CLINC150), um benchmark, uma força de máscara, 10 seeds.
- **Limitação do orquestrador:** `experiments/qwen_lora_sweep.py` encaminha
  `--rank`, `--slow-strength`, `--plasticity-budget`, `--arms`,
  `--target-plasticity` e `--hard`, mas **não** `--learning-rate-scale`, e não
  fixa `CUDA_DEVICE_ORDER`. Os dois precisam de patch com teste antes da
  calibração (seção H).
- **A sonda de mecanismo já responde a pergunta literal do orientador**, e
  responde que não, de graça. O valor marginal deste sweep é medir dinâmica real
  de treino, no host real, para a seção de negativos. É isso que ele compra, e é
  tudo o que ele compra.

## M. Registro de alterações

| Data | Alteração | Antes da run? |
|---|---|---|
| 23/11/2026 | criação. Rascunho, não congelado. Nenhuma seed executada. | sim |
