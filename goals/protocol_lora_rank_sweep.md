# Protocolo congelado — varredura de rank do SlowHeat-em-LoRA (braço cru)

> Pré-registro. Escrito **antes** de qualquer seed desta família.
> **ESTADO: CONGELADO em 24/11/2026, antes da primeira seed.**
> Autorização explícita do usuário registrada em 24/11/2026: rodar como
> medição de fechamento, indo para os negativos em qualquer desfecho, sem
> reabrir a linha de mecanismo.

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

`E` depende do rank, então o `lr_control` de cada rank precisa da sua própria
escala. **Medida, não estimada.**

Escala congelada: `--target-plasticity 0.85` nos braços mascarados e
`--learning-rate-scale 0.85` no `lr_control`, por rank. Escolha derivada, não
chutada: o runner resolve o knob de cada arm mascarado para `E = 0,85`, e o
`lr_control` multiplica o lr por 0,85. A coincidência do número é o ponto —
os dois removem a mesma plasticidade média, um por máscara e outro por passo.

**Verificado, não assumido.** O smoke test em r = 64 (o rank mais caro, onde a
fração da cabeça na superfície é menor) mediu:

| braço | `E_eff` (média da máscara) | `E_sup` (grandeza de pareamento) |
|---|---:|---:|
| `rank` | 0,850 | 0,851 |
| `leak` | 0,850 | 0,851 |
| `lr_control` | 1,000 | 0,850 |

`|E_rank − E_lr_control| = 0,00076` e `|E_leak − E_lr_control| = 0,00076`, ambos
abaixo da tolerância de 0,01. O alvo 0,85 é alcançável nos dois braços (o knob
resolve até `solved = 1.0`), então a calibração de duas passadas foi
desnecessária e não foi feita.

Nota de armadilha, registrada porque quase passou: `E_eff` sozinho reporta o
`lr_control` como 1,000 e faz um run pareado parecer despareado. É a mesma
classe de defeito da seção 5.1 do manuscrito (métrica com escopo errado). O
agregador agora publica as duas colunas e um gate automático.

**Contingência congelada:** se em algum rank o gate falhar (`|ΔE_sup| >= 0,01`),
o rank inteiro é re-rodado com o `lr_control` ajustado para o `E_sup` medido, e
o fato é registrado na tabela M. O resultado não é reinterpretado.

Gate de integridade em cada seed: `|E_tratamento − E_lr_control| < 0,01`. Gate
que falha invalida a seed; ela é re-rodada com a mesma seed, e o fato é
reportado (seção 3.2 do manuscrito).

## H. Verificação obrigatória antes da run

1. suíte LoRA verde no worktree;
2. `--learning-rate-scale` e `--alpha` encaminhados pelo orquestrador, com
   `CUDA_DEVICE_ORDER=PCI_BUS_ID` e o interpretador resolvido por
   `SWEEP_PYTHON` (as worktrees compartilham um venv que vive no checkout
   principal). Feito, com 19 testes verdes;
3. o escalonamento de rank respeita a ordem do CUDA do motoz
   (`CUDA_DEVICE_ORDER=PCI_BUS_ID`) e uma seed inteira fica **no mesmo modelo de
   card**; seeds de modelos diferentes não são comparáveis (~1 p.p. de
   diferença medida no projeto);
4. parâmetros treináveis por rank reportados na tabela (verificação, não
   resultado);
5. as seeds de F nunca rodaram com nenhum braço de LoRA — verificado: a banda
   `10_` não aparece em nenhuma tupla `*_SEEDS`, em nenhum `results/`, e os
   guardas do orquestrador (seeds confirmatórias do Split-MNIST e de LoRA)
   não a interceptam;
6. smoke test de ponta a ponta verde: a suíte do runner no CPU com as flags
   novas e o orquestrador na GPU com 1 seed, produzindo manifesto, agregado e
   gate passando.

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

Âncora medida: em r = 16 o host LoRA custa ~336 s (`vanilla`) a ~611 s
(mascarado) por seed; r = 64 tem ~4x os parâmetros de adaptador. O smoke test
não serve de estimativa (4 amostras contra 750 por tarefa).

**O tempo da primeira seed de cada rank é lido do log e reportado antes de a
fila continuar**; se estourar o orçamento previsto, o usuário decide se
corta rank ou segue. Estimativa de referência para 10 seeds x 4 braços x 3
ranks em 3 cartões: ~8 h de parede.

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
| 24/11/2026 | **Congelado.** Parser do orquestrador ganhou `--learning-rate-scale`
e `--alpha`; env do filho ganhou `CUDA_DEVICE_ORDER=PCI_BUS_ID`, herança de
`HF_HOME`/`PYTHONPATH` e `SWEEP_PYTHON`. Agregador passou a publicar `E_sup`
além de `E_eff` e a rodar o gate de pareamento. Seção G trocou a calibração de
duas passadas pelo pareamento verificado em smoke (0,00076). | sim — nenhuma
seed da banda executada |
