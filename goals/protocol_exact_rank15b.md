# Protocolo: varredura de rank do `exact` em 1.5B (SlowHeat sobre LoRA-FA)

> Pré-registro. Escrito **antes** de qualquer seed desta família.
> **ESTADO: CONGELADO em 25/11/2026, depois da seed de calibração (G) e antes
> da primeira seed da banda `25_`.**
> Pedido do Fachel em 25/11/2026 ("varredura de rank do exact"); escala, braços,
> número de seeds e correção escolhidos por ele na mesma data (ver E).

## A. O que motiva

O S15 (`goals/protocol_lora_scale15b.md`, 10 seeds da banda `24_`, r = 16) mediu
em Qwen2.5-1.5B `exact − frozen_a_control` = −0,0171 em `average_forgetting`,
IC95 [−0,0298; −0,0044], 9/10 seeds a favor, p_Holm = 0,043. Em 0.5B o mesmo
contraste tinha sido nulo (`docs/results/exact_decomposition_results.md`), e foi
esse nulo que arquivou o QB-2 (`goals/protocol_lora_rank_matched.md`, motivo 1:
"o braço de tratamento morreu"). O S15 derrubou esse motivo na escala 1.5B.

A pergunta do QB-2 (o `exact` depende de rank?) volta, agora na escala onde o
sinal existe e com o contraste que o QB-2 não tinha: `exact` contra
`frozen_a_control` **no mesmo rank**, o que controla o argumento "mais direções
fixas ajudam" (§J do QB-2), porque os dois braços têm o mesmo `A` congelado.

A sonda de mecanismo (`/mnt/B-SSD/fachel/probe_rank_leak.py`, máscara dura que
reverte o parâmetro, ou seja, o TETO de proteção) mostra que com `A` congelado a
deriva da saída protegida é 0,0000 em r = 8, 16, 32 e 64, enquanto no lora cru a
proteção morre em r = 64. Isso é o que diferencia esta hipótese das quatro que
falharam (§5.1 do `plano_metodo_lora.md`): não é um mecanismo novo, é o único
braço cujo teto de proteção não depende do rank, medido no único tamanho onde ele
mostrou efeito. Ressalva: o braço roda com máscara suave (`hard: false`, como no
S15), então a sonda limita o que é possível, não prevê o tamanho do efeito.

## B. Pergunta

O ganho do SlowHeat sobre o LoRA-FA visto no S15 (1) se replica em r = 16 numa
banda nova e (2) sobrevive quando o rank sobe para 32 e 64?

## C. Hipóteses

- **H1 (replicação).** Em r = 16, `exact − frozen_a_control` < 0 em
  `average_forgetting`.
- **H2 (rank).** O contraste continua < 0 em r = 32 e r = 64. Se a proteção exata
  é o que produz o ganho, nada na sonda prevê que ele morra com o rank.
- Nula: as diferenças pareadas se distribuem simetricamente em torno de zero.

**Convenção de sinal (fixada, sem leitura alternativa):** todo contraste é a
diferença CRUA `braço1 − braço2` da métrica. Em `average_forgetting`, diferença
NEGATIVA = braço1 esquece MENOS = **favorável** ao braço1. Em FAA, diferença
POSITIVA = favorável. "Favorável", "a favor" e "ganho" neste documento significam
exatamente isso. Exemplo: −0,02 em forgetting é favorável ao `exact`; +0,02 é
desfavorável.

## D. Falsificadores e critérios declarados antes da run

- **Falsificador de H1:** em r = 16, contraste ≥ 0 ou não significativo
  (p_Holm ≥ 0,05). O S15 passa a ser um resultado de banda única, reportado junto
  com esta não replicação; ele continua registrado como está.
- **Falsificador de H2 (artefato de rank baixo):** contraste favorável e
  significativo em r = 16, mas não significativo ou desfavorável em r = 64.
- **Critério de parada (§5.3 do plano):** se o `exact` ficar abaixo do `vanilla`
  em FAA média em todos os ranks, a linha encerra. Se nenhum rank der contraste
  primário favorável e significativo, a linha do SlowHeat-em-LoRA fecha também em
  1.5B, e não há segunda rodada de tuning.
- **Contraste desfavorável e significativo** em qualquer rank é reportado como
  tal (o SlowHeat piora sobre o LoRA-FA naquele rank).

## E. Decisões congeladas

| # | Decisão | Valor |
|---|---|---|
| E1 | Modelo | `Qwen/Qwen2.5-1.5B`, fp32 |
| E2 | Host | o do S15: CLINC150 `plus`, 10 domínios, 50 treino / 20 eval por classe, max_length 48, batch 8, 3 épocas, lr 1e-4, slow_strength 3,0, plasticity_budget 0,5 |
| E3 | Ranks | 16, 32, 64, com `alpha = r` (scaling alpha/r = 1 constante, como na varredura de rank) |
| E4 | Braços | `vanilla`, `frozen_a_control`, `exact` |
| E5 | Plasticidade | `--target-plasticity 0.85` (o mesmo do S15; o `exact` mede E_eff 0,85) |
| E6 | Pareamento | `exact` ↔ `frozen_a_control` por capacidade nominal e mesmo `A` congelado (B5 do S15). Sem gate de E_sup: o gate julga contra o `lr_control`, ausente aqui |
| E7 | Primário | `average_forgetting`, `exact − frozen_a_control` por rank |
| E8 | Teste | sinal exato bicaudal sobre as 15 diferenças pareadas |
| E9 | Correção | Holm sobre a família de 3 (um contraste primário por rank) |
| E10 | Seeds | 15 por rank, banda `25_` (F), as mesmas nos 3 ranks |
| E11 | Placa | uma seed inteira (3 braços) roda no mesmo processo e cartão; o modelo da placa fica em `environment.cuda_device` do manifesto |
| E12 | Código | worktree `dh-exactrank`, branch `exp/exact-rank-15b`, a partir de `b826467` (o commit que rodou o S15) |

**Escolhas do Fachel em 25/11/2026, antes de qualquer seed:** escala 1.5B;
braços `vanilla` + `frozen_a_control` + `exact`; 15 seeds com Holm sobre 3.

**Poder (calculado antes, com sinal exato).** Com 15 seeds e Holm sobre 3, o
rank de menor p precisa de 13/15 seeds a favor (p = 0,0074, × 3 = 0,022). Se a
probabilidade de uma seed sair a favor for q = 0,9 (o S15 deu 9/10), o poder por
rank é 0,82; com q = 0,8, é 0,40. Com 10 seeds o mesmo desenho só passava com
10/10 (9/10 dá 0,0215 × 3 = 0,064), poder 0,35 com q = 0,9: foi isso que levou a
15 seeds.

### Desvio declarado da regra §5.4 do `plano_metodo_lora.md`

A §5.4 exige `vanilla`, `lr_control`, `exact` e o novo, pareados em E. Este
protocolo **omite o `lr_control`**, por escolha do Fachel em 25/11. Motivo: o
contraste primário é `exact` contra `frozen_a_control`, que já isola o SlowHeat
dado o LoRA-FA; o `lr_control` pareia o braço cru (sem `A` congelado), que não está
nesta família. Consequência declarada: nenhuma afirmação deste protocolo separa o
`exact` de uma redução uniforme da taxa de aprendizado sobre a mesma superfície.

## F. Seeds

Banda `25_`, passo 25.011, 15 seeds:

```text
25_000_003, 25_025_014, 25_050_025, 25_075_036, 25_100_047,
25_125_058, 25_150_069, 25_175_080, 25_200_091, 25_225_102,
25_250_113, 25_275_124, 25_300_135, 25_325_146, 25_350_157
```

Verificada livre em 25/11 (`git grep` com borda de palavra de `25_?ddd_?ddd` em
todas as branches, `goals/ scripts/ experiments/ tests/ src/`: 0 ocorrências;
nenhum dir `seed_25dddddd` em `/mnt/B-SSD/fachel`). O único `seed_257053` existente
tem 6 dígitos e é de outra família.

Calibração: **seed 999**, fora da banda, verificada sem nenhum dir `seed_999`.

## G. Custo

Medido no S15 (r = 16, 1080 Ti): `vanilla` 691 s, `frozen_a_control` 686 s,
`exact` 997 s por seed, ~40 min por seed de 3 braços.

**MEDIDO (seed 999, r = 64, GTX 1080 Ti, 25/11, commit e21a0b4, 15:59 a 16:39).**
`vanilla` 690 s, `frozen_a_control` 670 s, `exact` 960 s: 39,7 min por seed de 3
braços, o mesmo custo de r = 16. Pico 8,3 GB (`exact`), cabe nos cartões de 11 e
12 GB. Fumaça: rank 64, alpha 64, `exact` com `masked_mean` 0,850 e `surface_plasticity`
0,527; `frozen_a_control` 0,619 (0,624 em r = 16 no S15: a fração de superfície
que sobrevive a congelar `A` não depende do rank). A seed 999 não entra na análise.

Custo: 45 seeds × ~40 min = ~30 h de GPU, ~10 h de parede nos 3 cartões (ranks em
sequência, 5 seeds por lane por rank).

## H. Execução

`scripts/launch_exact_rank15b.sh run`: ranks 16 → 32 → 64 em sequência, cada um
com as 15 seeds em pool rolante nas GPUs 0, 1 e 2 (`CUDA_DEVICE_ORDER=PCI_BUS_ID`).
Saída `results/exact_rank15b/rank_{16,32,64}/`, marcador `results/exact_rank15b/DONE`.
Retomável.

## I. Análise

`scripts/analyze_exact_rank15b.py results/exact_rank15b`. Primário: por rank,
`exact − frozen_a_control` em `average_forgetting`, média, IC95 t, contagem de
sinais, p de sinal exato, Holm sobre os 3 ranks. Secundários (Holm sobre 3 por
contraste, nunca promovidos): `frozen_a_control − vanilla` e `exact − vanilla` em
forgetting; os três contrastes em FAA. Relatar médias, `wall_clock_seconds` e
`surface_plasticity` por braço e a contagem de seeds por modelo de placa.

**Validação antes do congelamento:** o script, rodado com `--flat` sobre
`dh-scale15b/results/scale15b`, reproduz os números do S15: `exact −
frozen_a_control` d = −0,0171, IC95 [−0,0298; −0,0044], 9/10 a favor, sign_p
0,0215; `frozen_a_control − vanilla` d = −0,0819, 0/10 positivos, 0,0020; FAA
`exact − frozen_a_control` +0,0111, IC95 [−0,0016; +0,0239].

A interação com o rank é descritiva: 15 seeds por ponto não dão poder para
testá-la.

## J. Limitações declaradas

1. Sem `lr_control` (ver desvio em E).
2. Mistura de modelos de placa (1080 Ti e TITAN Xp) entre seeds; o pareamento
   fica dentro do cartão, mas a comparação ENTRE ranks não é pareada por placa.
3. `alpha = r` mantém o scaling constante; não é o mesmo que manter a norma do
   update constante.
4. Um só host (CLINC150) e um só tamanho (1.5B).

## K. Emendas

| Data | O quê | Antes de alguma seed da banda? |
|---|---|---|
| 25/11/2026 | criação, rascunho (commit e21a0b4) | sim |
| 25/11/2026 | custo medido na seed 999 (G) e congelamento | sim |
