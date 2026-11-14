# Resultado confirmatório F19: UPGD decomposto no MLP Split-MNIST

- Protocolo: docs/protocols/confirmatory_f19_upgd_decomp.md, congelado no commit 62e2779
  (com scripts/analyze_f19.py, scripts/run_f19_upgd.py, scripts/launch_f19.sh).
- Run: `PROTO_COMMIT=62e2779 bash scripts/launch_f19.sh`, 14/11/2026 02:54:53 a 03:02:20 (-03),
  CPU do Lab (linha CPU da planilha MOTOZ = Fachel), nice 10, OMP 6, um processo, 20 seeds x 4
  braços, exit 0, nenhuma seed rerodada.
- Hiperparâmetros: lr 0.03, sigma 0.001, beta_utility 0.999, E_cal 0.499, weight_decay 0
  (calibração em docs/notes/f19_calibration.md).
- Análise: `/home/fachel/novoenv/bin/python scripts/analyze_f19.py results/f19_upgd_decomp`,
  saída em results/f19_upgd_decomp/analysis_preregistered.txt (colada abaixo, literal).

## Saída literal da análise

```
results/f19_upgd_decomp: n seeds = 20 [23000011, 23008512, 23017013, 23025514, 23034015, 23042516, 23051017, 23059518, 23068019, 23076520, 23085021, 23093522, 23102023, 23110524, 23119025, 23127526, 23136027, 23144528, 23153029, 23161530]

INTEGRITY (checked before reading the primary)
  OK: 20/20 seeds x 4 arms, frozen lr/sigma/beta/E_cal in every config, V factor 1, |U - E_cal| < 1e-06, R permutation fixed, |E_M - E_R| <= 0.01
  E_M - E_cal per seed: +0.0002 +0.0002 +0.0003 +0.0002 +0.0001 +0.0001 +0.0001 +0.0002 +0.0001 +0.0001 +0.0002 +0.0002 +0.0002 +0.0002 +0.0001 +0.0002 +0.0003 +0.0002 +0.0001 +0.0002
  |E_M - E_R| per seed: max 0.000415
  mean E_M 0.499174  mean E_R 0.499490

PRIMARY: selection = FAA(M) - FAA(R), paired t two-sided, alpha 0.05 (single test, no correction)
  UPGD M - R: -0.24 pp IC95 [-0.37; -0.11] p 9.99e-04 2/20 sign p 0.0007 -> REFUTED (null bounded within +-0.5 pp)

SECONDARY (descriptive, no correction)
  plasticity U - V: -1.52 pp [-1.71; -1.34] 0/20 p 6.92e-13
  shape R - U: -0.03 pp [-0.09; +0.02] 6/20 p 1.76e-01
  M - U: -0.27 pp [-0.40; -0.14] 2/20 p 2.83e-04
  M - V: -1.80 pp [-1.97; -1.63] 0/20 p 6.10e-15
  forgetting M - R: +0.11 pp [-0.05; +0.27] 10/20 p 1.54e-01
  means FAA: replay_upgd_vanilla 0.7670  replay_upgd 0.7490  replay_upgd_uniform 0.7518  replay_upgd_random_fixed 0.7514

PER SEED (FAA; E = run-mean UPGD factor)
  seed      V       M       U       R       M-R      E_M      E_R
  23000011 0.7624  0.7400  0.7442  0.7426   -0.26  0.49919  0.49951
  23008512 0.7978  0.7770  0.7800  0.7796   -0.26  0.49923  0.49942
  23017013 0.7384  0.7172  0.7182  0.7182   -0.10  0.49929  0.49962
  23025514 0.7816  0.7688  0.7722  0.7716   -0.28  0.49916  0.49955
  23034015 0.7532  0.7344  0.7398  0.7388   -0.44  0.49912  0.49944
  23042516 0.7666  0.7494  0.7516  0.7502   -0.08  0.49912  0.49944
  23051017 0.7608  0.7436  0.7458  0.7438   -0.02  0.49915  0.49943
  23059518 0.7674  0.7548  0.7608  0.7604   -0.56  0.49919  0.49957
  23068019 0.7592  0.7414  0.7472  0.7482   -0.68  0.49905  0.49936
  23076520 0.7544  0.7286  0.7346  0.7334   -0.48  0.49915  0.49938
  23085021 0.7692  0.7506  0.7524  0.7526   -0.20  0.49919  0.49957
  23093522 0.7600  0.7402  0.7420  0.7408   -0.06  0.49917  0.49946
  23102023 0.7554  0.7384  0.7360  0.7370   +0.14  0.49923  0.49949
  23110524 0.7912  0.7710  0.7720  0.7742   -0.32  0.49917  0.49958
  23119025 0.7644  0.7476  0.7556  0.7554   -0.78  0.49909  0.49942
  23127526 0.7608  0.7410  0.7454  0.7464   -0.54  0.49920  0.49948
  23136027 0.7700  0.7492  0.7494  0.7492   -0.00  0.49927  0.49957
  23144528 0.7762  0.7654  0.7628  0.7630   +0.24  0.49920  0.49951
  23153029 0.7872  0.7714  0.7736  0.7714   +0.00  0.49907  0.49946
  23161530 0.7638  0.7504  0.7514  0.7512   -0.08  0.49924  0.49953
```

## Aplicação da regra

Integridade OK (G1-G6), lida antes do primário. Primário FAA(M) - FAA(R) = -0.24 pp,
IC 95% [-0.37; -0.11], p 1.0e-3, M acima de R em 2/20 seeds: média <= 0, logo **REFUTADO**
pela regra congelada. O IC inteiro fica dentro de +-0.5 pp, então o script também marca "nulo
limitado"; mas o IC exclui 0 pelo lado negativo: a alocação por utilidade do UPGD é
ligeiramente PIOR que a mesma distribuição de fatores em pesos aleatórios fixos neste host.

Decomposição na mesma banda (secundários, descritivos): plasticidade U - V -1.52 pp (0/20),
forma R - U -0.03 pp (n.s., 6/20), seleção M - R -0.24 pp (2/20); soma M - V = -1.80 pp
(0/20). Quase todo o efeito de UPGD sobre V aqui é plasticidade: o fator ~0.5 (E_M 0.4992)
equivale a meio passo, e meio passo custa 1.5 pp de FAA no replay. Forma e seleção não ajudam.

Ressalvas: calibração tunou V, não UPGD, e FAA(V) ainda subia na borda da grade (lr 0.03);
UPGD roda dentro do replay, fora do regime para o qual foi desenhado; um benchmark, MLP.
