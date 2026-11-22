# QLM: braço M (`exact`) do Qwen-LoRA nas seeds do pareamento de plasticidade

Status: CONGELADO antes da primeira seed (o commit deste arquivo vem antes do lançamento).
Worktree: /mnt/B-SSD/fachel/dh-qlm, branch exp/qlm-exact-pm-seeds, base 650ee58 (main).
Pedido: Fachel, 19/11/2026 ("rode o QWEN-LORA para extrair o M").

## Por que

A linha Qwen-LoRA da Tabela 1 tem a célula M − U vazia ("--") e a linha da Tabela D-four
não tem médias de M: os braços V, U e R vêm do pareamento de plasticidade (PM, seeds
6.000.003+, commit 45de59e) e o M (`exact`) só existe na decomposição (RC, seeds 5.000.003+,
commit f5d77ce). Seeds diferentes, nada pareado. Esta run roda SÓ o braço `exact` nas 10
seeds do PM, com a mesma configuração do PM, para que M − U, M − R e M − V sejam pareados.

## Braços (mapeamento da Tabela 1)

| papel | braço | origem | E superfície |
|---|---|---|---:|
| V | vanilla | PM (já rodado) | 1,000 |
| U | lr_control, lr x 0,6224617 | PM (já rodado) | 0,622 |
| R | frozen_a_control (LoRA-FA) | PM (já rodado) | 0,622 |
| M | exact (A congelada + máscara SlowHeat em B, target_plasticity 0,85) | ESTA run | - |

Configuração do M copiada do manifest do PM (seed 6000003) e do RC (target_plasticity 0,85):
Qwen/Qwen2.5-0.5B, 10 tarefas Split-CLINC150, train 50/classe, eval 20/classe, max_length 48,
batch 8, 3 épocas/tarefa, lr 1e-4, rank 16, alpha 16, slow_strength 3,0, plasticity_budget 0,5,
soft, leak min, target_plasticity 0,85. `--learning-rate-scale 0,6224617129892229` é passado
igual ao PM, mas só afeta `lr_control` (experiments/qwen_lora_slowheat.py, linha ~246), então
não muda o `exact`.

Seeds: as 10 do PM (PLASTICITY_MATCHED_SEEDS), nenhuma nova.

## Portão-âncora (antes de qualquer seed do PM)

Roda `--arms exact` sozinho na seed 5000003 do RC, com a config do RC, no código atual.
Passa se FAA e esquecimento médio do `exact` ficarem a <= 0,0005 (0,05 pp) do manifest do RC
(results/exact_decomposition/seed_5000003/manifest.json em dual-heater-mlp). Isso verifica de
uma vez: (1) o código de 650ee58 reproduz o de f5d77ce para este braço; (2) rodar `exact`
sozinho dá o mesmo que rodá-lo depois de vanilla e frozen_a_control; (3) a GTX 1080 Ti da
GPU 0 reproduz o hardware do RC. Se falhar, a fila para e nada do PM roda.

## Endpoints e testes

Endpoint da Tabela 1 para esta linha: FAA (pp). Contraste da célula vazia: M − U.

Primário (1 teste, sem família): M − U em FAA, 10 seeds pareadas, teste de sinal exato
bicaudal + IC95 t pareado. Confirma se média > 0 e p < 0,05.

Secundários (descritivos, sem correção): M − R e M − V em FAA; os quatro endpoints
(retenção da tarefa 1 = accuracy_matrix[-1][0], aquisição da última = accuracy_matrix[-1][-1],
esquecimento médio, FAA) para M, e M − U, M − R em cada um, com média, IC95 t e contagem
de seeds positivas.

Prior declarado (não é parte do teste): no RC, exact − frozen_a_control deu FAA +0,0069 (5/5),
e no PM frozen_a_control − lr_control deu FAA +0,0992 (10/0). Espera-se M − U ~ +0,10 e
M − R ~ 0.

O M − R pareado aqui NÃO substitui o rc.EF registrado (confirmatório do RC); entra como
secundário ao lado dele.

## Análise

scripts/analyze_qlm.py, escrito e validado antes do lançamento: com frozen_a_control no
lugar de M, reproduz o pm.FL.faa registrado (+0,0992, 10/0). Lê os manifests do PM em
/mnt/B-SSD/fachel/dual-heater-mlp/results/plasticity_matched e os novos em
results/qlm_exact_pm_seeds.

## Custo

exact ~611 s/seed no RC; 10 seeds + âncora em uma GPU ~ 1h55. GPU 0 (GPUs 1 e 2 ocupadas por
outro usuário em 19/11). Na sequência, na mesma GPU, roda o BH (dh-bh).

## Emenda A1 (22/11/2026, antes de qualquer seed do PM rodar)

Motivo: a âncora de 19/11 na GTX 1080 Ti falhou por ~1 pp. O diagnóstico do mesmo dia rodou o
código do RC (0de1efb) na mesma 1080 Ti e deu FAA 0,619 / esquecimento 0,33556, idêntico ao
código atual nessa placa; o RC original rodou na TITAN Xp (0,62833 / 0,32519). Conclusão: o
código está limpo, a diferença vem do modelo da placa. Nenhuma seed do PM chegou a rodar.

Mudanças (ok do Fachel 22/11, "tem meu ok para tudo"):
1. Âncora roda na GPU 2 (TITAN Xp, a placa do RC), mesmo comando e mesma tolerância (0,0005).
   Saída em results/qlm_exact_pm_seeds/anchor_titan/. A âncora antiga (1080 Ti) fica como está.
2. Cada seed do PM roda no mesmo MODELO de placa em que o manifest do PM daquela seed rodou
   (environment.cuda_device), conferido pelo launcher antes de cada seed: TITAN Xp em 6000003,
   6075041, 6150077, 6225119 (GPU 2); GTX 1080 Ti nas outras 6 (GPUs 0 e 1).
3. Endpoints, testes, seeds, configuração e scripts/analyze_qlm.py não mudam.

Launcher: scripts/launch_qlm_pinned.sh (log results/qlm_pinned.log). A GPU 2, depois das seeds
TITAN Xp do QLM, recebe a lane do C3h (dh-c3h, 6 jobs TITAN Xp restantes), experimento independente.
