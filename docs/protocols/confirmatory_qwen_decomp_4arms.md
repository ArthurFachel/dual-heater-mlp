# Protocolo confirmatório F18: decomposição do Qwen-FT num braço único (4 braços, banda nova)

Status: CONGELADO no commit que adiciona este arquivo, antes de qualquer seed. Autor: Venus, liberado pelo Fachel
("Pode ja escrever, e rode a Decomposição do QWEN", 13/11/2026). Plano: ~/Desktop/dual-heat-direcoes/plano-icml/
01_tarefas.md (T3, células faltantes) e a resposta de 13/11 17:35 no #home (passo 2 do próximo passo).

## Por que este run existe
A linha Qwen-FT da Tabela 1 do artigo ICML é a última que mistura bandas de seeds: a plasticidade vem do F14
(seeds 200-209, descritivo), a forma do F15 (300-309, descritivo, R ressorteado) e a seleção de três bandas
diferentes (F15 300-309 +4,10 pp C; F16 400-409 +1,50 pp REFUTADO; F17 600-619 +5,25 pp C, 20 seeds). Os três
termos não somam M - V porque não vêm das mesmas seeds. Este run mede os quatro braços (V, M, U, R fixo) no MESMO
processo por seed, em banda nova, para a linha ter a decomposição completa em seeds compartilhadas, como o T3c
(MLP), o T3a (LM-410M) e o T3b (BERT-soft) fizeram.
O que este run NÃO muda: o F14 continua o confirmatório de M - U; o F16 continua REFUTADO no registro; o F17
continua o confirmatório de M - R com 20 seeds e poder calculado. Aqui M - U e M - R são réplicas; o que é novo é a
forma R - U (nunca medida no Qwen-FT) e a decomposição na mesma banda.

## Desenho (código existente, sem mudança)
experiments/qwen_iso_plasticity.py no commit 8cc07cf (mesmo código do F16/F17; os commits seguintes do branch
exp/f17-hard-random-fixed-20 só tocam docs/ e results/). Worktree novo /mnt/B-SSD/fachel/dh-qwen-decomp, branch
exp/qwen-decomp-4arms, para o run não compartilhar results/ nem o índice do git com o F17.
CLINC150 "plus" sem OOS, 10 domínios (banking credit_cards kitchen_and_dining home auto_and_commute travel
utility work small_talk meta), class-IL com mascaramento de logits das classes vistas, 120 passos por tarefa,
lr 1e-5, batch 2, max_length 64, E* = 0,75, fp32, um processo por seed.
Braços (todos já declarados no código):
- V `vanilla`: sem máscara, sem escala.
- M `hard_b0.75`: máscara dura binária nas unidades de topo por importância, orçamento b = E* = 0,75 (o único
  orçamento em que a máscara dura alcança E*); é o braço do F14/F15/F16/F17.
- U `reduced_lr`: lr multiplicado por 0,75 em toda a superfície treinável, sem máscara (o controle uniforme).
- R `hard_random_fixed_b0.75`: máscara dura com o MESMO número de unidades protegidas, sobre um conjunto aleatório
  sorteado uma vez e mantido para toda a run (`fix_random_heat`, seed + 500 000); é o braço do F16/F17.
Runner: scripts/f18_qwen_decomp_4arms.sh (cópia do runner do F16 trocando a lista de braços, ROOT e o marcador de
fim). Lançador com guardas: scripts/launch_f18.sh (exige HEAD = commit do protocolo, árvore limpa, nenhum
qwen_iso_plasticity rodando).

## Seeds
700 a 711 (12), banda nova. Verificado antes deste commit: nenhum diretório results/*/seed7xx nem manifest com
seed 700-711 em dh-qwen-f14, dh-f17 e dual-heater-mlp; nenhuma menção a 700-711 em docs/protocols. Bandas já
gastas: 200-209 (F14), 300-309 (F15), 400-409 (F16), 500-509 (P1), 600-619 (F17).

## Integridade (lida antes do primário; falha invalida a run, não se reinterpreta)
- Todas as 12 seeds com os QUATRO braços e sem `discarded`.
- Em M e R: máscara dura binária em todas as fronteiras, mesmo número de fronteiras e MESMA contagem de unidades
  protegidas por fronteira.
- Em R: conjunto protegido constante entre fronteiras (mesmo digest em toda a run) e diferente do conjunto de M na
  mesma fronteira.
- Em U: nenhuma máscara registrada (`registered_mask_count` = 0), lista de fronteiras vazia, `learning_rate_scaled`
  verdadeiro.
Checadas por scripts/analyze_qwen_decomp.py, que imprime OK ou FALHOU e as seeds problemáticas.

## Endpoint e regra (congelados)
Primário: seleção D = retenção da tarefa 0 (M - R fixo), por seed, no eval final. t pareado bicaudal, alfa 0,05,
teste único (sem família).
- CONFIRMADO se média > 0 e p < 0,05.
- REFUTADO se o IC 95% inclui 0 ou a média é <= 0.
Secundários (descritivos, todos reportados): na retenção da tarefa 0, plasticidade U - V, forma R - U, M - U
(réplica do F14), M - V, e a soma dos três termos versus M - V; os mesmos contrastes em
`final_average_accuracy` e `acquisition_last_task`; médias absolutas dos quatro braços; teste do sinal.
Nenhuma seed é descartada; seed que falhar é rerodada com a mesma seed e o fato é reportado. Sem parada antecipada
e sem leitura do primário antes das 12 seeds.

## Análise
scripts/analyze_qwen_decomp.py (rodar com /home/fachel/novoenv/bin/python), escrita antes da run. Validação:
- no F14 (V, U, M das seeds 200-209) reproduz M - U +5,67 pp [+3,00; +8,33] 9/10, U - V +1,60 pp [+0,29; +2,91]
  8/10 e M - V +7,27 pp, iguais ao registro do F14;
- no F17 (M, R das seeds 600-619) reproduz M - R +5,25 pp [+3,25; +7,25] 19/20, p 2,74e-5, FAA +5,03 pp e
  aquisição +0,02 pp, iguais ao registro do F17.
Smoke em GPU antes do lançamento (seed 799, 2 passos por tarefa, dois domínios, GPU 2, saída em /tmp): os quatro
braços escrevem manifest, integridade OK, análise roda ponta a ponta. Diretório de smoke apagado antes do run.

## Custo
F16 (3 braços): ~30 min por seed. Com 4 braços, ~40 min por seed [A]. 12 seeds, 4 por placa nas GPUs 0 1 2:
~2,7 h. Planilha MOTOZ na conferência de 13/11: "Em uso" = Fachel nas GPUs 0, 1 e 2, sem reserva em nenhuma, e
nvidia-smi em 0% nas três.

## Limitações declaradas
Host de classificação, não NTP; 120 passos por tarefa; só E* = 0,75; retenção absoluta baixa no melhor braço
(4,8 a 9,0% nos runs anteriores), então os termos são medidos perto de um piso; uma única ordem de tarefas.
