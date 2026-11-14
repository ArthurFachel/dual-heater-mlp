# Protocolo confirmatório T3b: braços aleatório (soft) e vanilla no BERT CLINC150 (soft força 30)

Status: PROPOSTO, aguardando ok do Fachel. Vira CONGELADO no commit que o adiciona, antes de qualquer
seed. Autor: autopiloto (Contraprova), 12/11/2026, depois do T3a fechar a linha LM-410M.

## Por que este run existe
Na Tabela 1 do artigo ICML, a linha "BERT, soft, 5 pares" tem só M - U confirmado (F12,
docs/protocols/confirmatory_bert_soft30.md @ 77ebece: +2,93 a +5,20 pp de retenção T1, 5/5 pares). Forma (R - U)
e seleção (M - R) estão como "not run"; a plasticidade (U - V) é só descritiva (c). Este run adiciona o braço
aleatório SOFT (que não existia no código) e roda os 4 braços (V, M, U, R) no MESMO processo por seed, em banda
de seeds nova, para que os três termos compartilhem seeds e somem M - V. É o análogo do T3c (MLP) e do T3a (LM).

## Braços (código: experiments/split_clinc150.py neste commit)
- vanilla (V): sem SlowHeat, referência.
- slowheat_magnitude_soft_b30 (M): soft, força 30, orçamento 0,50 em FFN + atenção, critério magnitude (= F12).
- slowheat_uniform_soft_b30 (U): modo `uniform_soft` (= F12): média da máscara soft em toda entrada coberta.
- slowheat_random_soft_b30 (R): modo NOVO `random_soft`: depois de cada consolidação, o vetor de proteção soft de
  cada estado é permutado entre as unidades (`permute_slowheat_protection`, seed = seed*1_000_003 + stage*10_007 +
  101). Mesma contagem protegida, mesmo multiconjunto de valores de lr-scale, mesma plasticidade média que M;
  só muda QUAL unidade recebe cada valor. Ressorteado a cada fronteira (como o random_hard existente); com 2
  tarefas há uma fronteira que importa (após T1), então na prática é um sorteio fixo.
Config comum idêntica ao F12 exceto o dispositivo: SplitCLINC150Config(device=cuda, evaluate_test=False), 4 épocas/tarefa, budget 0,50,
pares de domínio PAIRS do F12. Runner: scripts/run_t3b_bert_random_soft.py (cópia do run_confirm_bert_soft30.py
com o braço R e a banda nova). Saída results/t3b_bert_random_soft/<T1>__<T2>/budget_0.5.

## Seeds
Banda nova 21.000.037 + 8.111k, k = 0..19 (grep -rn "21_000_037" sem ocorrências antes deste commit).
Os braços M e U rodam de novo nessa banda (não reusam o F12): o F12 continua o registro confirmatório de M - U; aqui
M - U é réplica descritiva.

## Integridade (lida antes do primário; falha invalida, não se reinterpreta)
- Todas as 20 seeds dos 5 pares com os 4 braços e results.json.
- Protocol.json de R com plasticity_mask_mode = random_soft e slow_strength igual ao de M.
- protected_fraction por estado na fronteira 0 (capacity_history[0]) idêntica entre M e R na mesma seed.

## Endpoint e regra (congelados)
Primário: seleção D = task1_retention(M) - task1_retention(R), por seed e par; t pareado bicaudal, Holm sobre os
5 pares, alfa 0,05.
- CONFIRMADO (por par) se média > 0 e p_Holm < 0,05. REFUTADO se IC 95% inclui 0 ou média <= 0.
- Leitura geral: CONFIRMA se >= 4 de 5 pares confirmados (mesma regra do F12).
Secundários (descritivos, todos reportados): forma R - U; plasticidade U - V; M - U (réplica do F12); M - V; os
mesmos contrastes em final_average_accuracy e task2_acquisition; médias de retenção T1 por braço.
Nenhuma seed descartada; run que falhar é rerodado com a mesma seed e o fato é reportado.

## Análise
scripts/analyze_t3b.py (rodar com /home/fachel/novoenv/bin/python), escrita antes da run. Validação: com
`--validate` roda nos dados do F12 (sem braço R) e reproduz M - U +4,07 / +4,40 / +3,20 / +2,93 / +5,20 pp e
U - V +7,47 / +6,97 / +5,48 / +5,52 / +12,10 pp. Smoke (seeds 998 e 999, 1 época, par banking -> credit_cards,
CPU): os 4 braços escrevem results.json, integridade OK, análise roda ponta a ponta.

## Testes
tests/test_random_soft.py (4 testes): config aceita o modo; random_soft registra máscara SOFT (hard=False);
permutação preserva o multiconjunto e a contagem, move unidades, é determinística por seed e muda com a seed;
mantém valores soft (não binariza). Mutação dirigida: 4 mutantes (registra hard; não permuta; binariza; ignora a
seed) todos mortos. Suíte inteira: 1093 passed, 1 falha pré-existente (test_hard_vs_soft_documents, CNN report).

## Dispositivo (desvio declarado em relação ao F12)
O F12 rodou em CPU. Este run roda em GPU (device=cuda, uma placa visível por processo, CUDA_DEVICE_ORDER=PCI_BUS_ID),
por decisão do Fachel (13/11/2026, "rode o T3b no Lab em todas as GPUs"). Mesmo código, mesma config, mesmas
seeds; muda só a aritmética de ponto flutuante do dispositivo. Os 4 braços de cada seed rodam no mesmo processo e na
mesma placa, então o pareamento por seed é preservado. Smoke em GPU (seed 999, 1 época, par banking -> credit_cards)
antes do lançamento: 4 braços com results.json, protocol.json de R = random_soft.

## Custo
F12: ~110 min por par (3 braços, 20 seeds, 4 threads, CPU). Em GPU: 5 processos (um por par) distribuídos nas
GPUs 0 1 2 (pares 1 e 4 na 0, 2 e 5 na 1, 3 na 2). Duração em GPU não medida antes; estimativa < 2,5 h.

## Limitações declaradas
Dois tarefas por par (uma fronteira útil), então aleatório fixo e ressorteado coincidem; 5 pares de domínio;
força 30 e orçamento 0,50 herdados do F12.
