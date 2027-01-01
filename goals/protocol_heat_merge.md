# Protocolo: heat na consolidação do LoRA (caminho B), Qwen2.5-1.5B

> Pré-registro. Escrito ANTES de qualquer seed da banda `27_`.
> ESTADO: CONGELADO em 27/11/2026 02:1x, depois da calibração (seed 998, fora da
> banda) e antes da primeira seed da banda 27_. Nada acima de §I mudou depois da
> calibração; §H e §I ganharam os números medidos.
> Pedido do Fachel em 27/11/2026 ("aplique e teste o B, rode no LAB em um QWEN 1.5
> e no kaggle em um llama 7b"), depois de escolher o caminho B no brainstorming
> e de dizer que o objetivo é um método LoRA que ganhe por conta própria.

## A. Por que este mecanismo difere dos que falharam (§5.1 do plano_metodo_lora.md)

Os mecanismos que falharam no LoRA (`rank`, `leak`, `slice`, hook original, e o
`exact` contra `frozen_a_control`/`random_fixed` no 0.5B e no SR15 em 1.5B) têm
uma coisa em comum: o fator de heat age no PASSO DO OTIMIZADOR, durante o
treino, dentro do gargalo de rank r. Dois fatos medidos apontam para esse lugar
como o problema, não para o sinal:

1. No FT completo, a mesma seleção paga (F18: +4,25 pp, 11/12). No LoRA, a
   seleção empata com linhas aleatórias fixas (C3g, C3f: 0,7% do ganho).
2. Com A congelado, o que paga é a restrição dura e global; toda proteção fina
   aplicada ao update fica abaixo de não fazer nada (§2 do plano).

O braço `merge_heat` usa o MESMO tracker, o MESMO orçamento, a MESMA
consolidação e o MESMO fator `1/(1 + beta * slow_heat)` do `exact`, mas:

- treina um LoRA completo (A e B treináveis, sem máscara) em cada tarefa;
- na fronteira, multiplica cada LINHA DE SAÍDA do delta pronto
  `scaling * B A` pelo fator vindo da importância das tarefas ANTERIORES, e
  guarda o resultado num banco congelado de baixo rank (`(A, diag(f) B)`);
- começa a tarefa seguinte com um adapter novo (A Kaiming, B zero, Adam vazio).

A seleção passa a agir sobre linhas do espaço de pesos (a superfície onde ela
funcionou no FT), depois do treino (sem interação com o Adam nem vazamento pelo
A compartilhado durante a otimização). Essa é a hipótese: o lugar errado, não o
sinal errado.

## B. Pergunta

Aplicar o heat na consolidação do delta de cada tarefa reduz o esquecimento
mais do que reter a mesma fração do delta de forma uniforme, e o método
resultante bate o melhor braço LoRA atual (`exact`)?

## C. Braços (r = 16, alpha = 16, fp32, Qwen2.5-1.5B, CLINC150 10 domínios)

| braço | treino | fronteira |
|---|---|---|
| `vanilla` | um LoRA contínuo | nada |
| `exact` | A congelado, linhas de B mascaradas (referência obrigatória §5.4) | consolida heat |
| `merge_full` | LoRA completo por tarefa | banco com f = 1 |
| `merge_uniform` | idem | banco com f = E em toda linha |
| `merge_heat` | idem | banco com f = fator do heat das tarefas anteriores |
| `merge_random` | idem | fatores do `merge_heat` em ordem aleatória fixa de linhas |

Hiperparâmetros iguais aos do S15/SR15: `--slow-strength 3.0
--plasticity-budget 0.5 --target-plasticity 0.85`, demais padrões do runner.

Pareamento: `--target-plasticity 0.85`. Nos `merge_*` o knob é resolvido para que
a fração retida do delta (média do fator ponderada por elemento,
`merge_plasticity`) seja 0,85 em toda fronteira a partir da 2ª tarefa (na 1ª não
há heat; os quatro retêm 1,0). `merge_uniform` usa 0,85 por construção.
`exact` segue o próprio controlador, como no S15.

Desvio declarado da §5.4 do plano: o `lr_control` sai. Ele é o controle uniforme
do mascaramento NO TREINO; o controle pareado do mecanismo B é o
`merge_uniform`, que retém a mesma fração do delta sem seleção.

## D. Hipóteses e contrastes primários

Convenção de sinal: diferença CRUA `braço1 − braço2`. Em `average_forgetting`,
negativo = braço1 esquece menos = favorável. Em FAA, positivo = favorável.

- P1 (mecanismo): `merge_heat − merge_uniform` em `average_forgetting` < 0.
- P2 (seleção): `merge_heat − merge_random` em `average_forgetting` < 0.
- P3 (ganha por conta própria): `merge_heat − exact` em FAA > 0.

Teste: sinal exato bicaudal sobre as 15 diferenças pareadas por seed, Holm
sobre os 3. Confirmado = favorável e p_Holm < 0,05.
Com 15 seeds e Holm sobre 3, o menor p precisa de 13/15 a favor (p = 0,0074).

## E. Falsificadores e parada (declarados antes)

- P1 não confirmado: o heat não acrescenta nada na consolidação além de reter
  menos delta. A linha B fecha, sem segunda rodada de tuning.
- P1 confirmado e P2 não: a forma (proteger uma parte das linhas) paga, a
  escolha das linhas não. Mesmo padrão do C3g; reportar como tal.
- Parada (§5.3): `merge_heat` abaixo do `vanilla` em FAA média encerra a linha,
  independente de P1/P2.
- Só P1 e P2 e P3 juntos sustentam "método LoRA que ganha por conta própria".

## F. Secundários (descritivos, sem correção)

`merge_heat − vanilla` (FAA, forgetting); `merge_full − vanilla` (efeito da
estrutura adapter-por-tarefa); `merge_uniform − merge_full`; BWT; acurácia
logo após cada tarefa (aquisição).

## G. Validade (antes do primário; seed inválida sai e é reportada)

- V1: as 6 colunas de cada seed no mesmo processo e no mesmo cartão.
- V2: `|merge_retained_mean − 0,85| <= 0,01` em `merge_uniform`,
  `merge_heat` e `merge_random`, e `merge_retained` = 1,0 na fronteira 0.
- V3: a calibração resolveu (`solved = 1`) em toda fronteira >= 1 dos
  `merge_heat`/`merge_random`.

## H. Calibração e deriva de código (seed 998, fora da banda)

Antes da banda: seed 998, os 6 braços, numa GTX 1080 Ti (mesmo modelo de cartão
do C15). `vanilla` e `exact` têm que reproduzir os números do C15 seed 998
(`dh-scale15b/results/...`), porque este commit mexe no carregamento do modelo
(AutoModelForSequenceClassification) e no padding do tokenizer. Divergência
acima de 1e-6 em FAA bloqueia a banda até ser explicada. A calibração mede o
custo por braço e verifica V2/V3; não olha contraste.

### H.1 Calibração medida (seed 998, 1080 Ti, commit 8e35e9c, 00:36 a 02:00)

- Deriva: vanilla e exact idênticos ao C15 seed 998 (diferença 0,0 em FAA e em
  forgetting). Banda liberada.
- V2: retenção 1,0 na fronteira 0 e 0,85 exatos nas fronteiras 1 a 9 em
  merge_uniform, merge_heat e merge_random. V3: toda calibração resolvida.
- Custo: 4928 s de braços (vanilla 645, exact 952, merge_full 725,
  merge_uniform 725, merge_heat 941, merge_random 940), 84 min de parede.
- Números da seed 998 ficam fora de qualquer teste.

## I. Seeds, custo, placas

- Banda `27_`: 27.000.003 a 27.350.157, passo 25.011, 15 seeds (verificada
  sem uso por grep nos manifests e configs de todos os `dh-*`).
- Custo estimado (C15: 67,3 min por 5 braços numa 1080 Ti, ~13,5 min por braço):
  ~81 min por seed de 6 braços, ~20 h de GPU, ~7 h de parede em 3 cartões.
  Estimativa; a calibração mede.
- Uma seed inteira por cartão em pool rolante (`experiments.qwen_lora_sweep`),
  modelo do cartão no manifesto (`environment.cuda_device`).

## J. Lane Kaggle (Llama-2-7B, EXPLORATÓRIA)

`NousResearch/Llama-2-7b-hf` (espelho sem gate do Llama-2-7b), 2x T4, base em
fp16 dividida nos dois cartões (`--shard`), LoRA e cabeça em fp32, escala de
loss estática 1024 (o fator de heat é invariante a escala; gradientes são
desescalados antes do clip). Braços: `vanilla`, `exact`, `merge_uniform`,
`merge_heat`, `merge_random`. Seeds 997, 996, 995 (fora de qualquer banda).
Não entra em nenhum teste: precisão, hardware e modelo diferentes, n = 3.
Serve para ver se a direção dos contrastes do Lab aparece em 7B.

## K. Limitações declaradas

- Host de classificação (CLINC150), não o benchmark generativo padrão.
- `merge_*` mudam duas coisas contra o `vanilla` (adapter por tarefa e banco
  congelado); por isso o primário é contra `merge_uniform`/`merge_random`,
  que compartilham toda a estrutura.
- Merging de adapters por tarefa (MagMax, TIES) e LoRA por tarefa (O-LoRA,
  InfLoRA) são vizinhos próximos; a comparação com eles fica fora deste teste.
