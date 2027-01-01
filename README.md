# SlowHeat: how much of a continual-learning gain is just learning less?

Research code for neuron-level protection in continual learning, and for the
controls that show what such protection is worth.

A method that protects important neurons does two things at once. It chooses
*where* the network may change, and it reduces *how much* the network changes.
The second effect alone already reduces forgetting. This repository splits the
gain of a masking method into three paired terms:

```text
M - V  =  (U - V)     +  (R - U)  +  (M - R)
          plasticity     shape       selection
```

| Arm | What it is |
|---|---|
| **V** | the unprotected learner |
| **U** | every update scaled by the method's mean factor, with no selection |
| **R** | the method's mask placed on randomly chosen units |
| **M** | the method, with units chosen by importance |

Only the last term, selection, is evidence that the importance score matters.

Status: active research, not yet published.

## Results at a glance

Differences in percentage points; positive favours the first arm. Brackets are
95% paired *t* intervals over seeds. Selection was the preregistered primary
contrast in every row; the other two columns are descriptive.

| Setting | Endpoint | Seeds | Plasticity U - V | Shape R - U | **Selection M - R** |
|---|---|---:|---:|---:|---:|
| MLP, Split-MNIST, Replay | final accuracy | 20 | +0.02 | -0.28 | **+1.14** [+0.64, +1.64] |
| MLP, Split-MNIST, DER++ | final accuracy | 20 | +1.59 | +0.47 | **+1.14** [+0.87, +1.40] |
| MLP, Split-MNIST, calibrated Replay | final accuracy | 20 | +0.66 | +0.09 | **+1.19** [+0.71, +1.66] |
| MLP, Split-MNIST, ER-ACE | final accuracy | 20 | -0.56 | -0.37 | **+0.79** [+0.37, +1.20] |
| MLP, Permuted-MNIST, hard mask | final accuracy | 10 | +3.17 | +12.34 | **+3.22** [+1.95, +4.49] |
| BERT (4 layers), CLINC150, 5 domain pairs | first-task retention | 20 per pair | +4.88 to +11.20 | -0.75 to -0.40 | **+3.62 to +6.07** |
| Qwen2.5-0.5B, FFN fine-tuning, CLINC150 | first-task retention | 12 | +0.47 | +0.83 | **+4.25** [+2.31, +6.19] |
| UPGD (external method), Split-MNIST, Replay | final accuracy | 20 | -1.52 | -0.03 | **-0.24** [-0.37, -0.11] |

Sources: [MLP](results/t3c_random_fixed_mlp/analysis_preregistered.txt),
[BERT](docs/results/confirmatory_t3b_bert_random_soft_results.md),
[Qwen](docs/results/confirmatory_qwen_decomp_4arms_results.md),
[UPGD](docs/results/confirmatory_f19_upgd_decomp_results.md).

### What went against the method

- **Qwen is unstable.** An earlier 10-seed run of the same selection contrast
  failed its preregistered test: +1.50 [-0.07, +3.07], p = 0.060
  ([F16](docs/results/confirmatory_qwen_hard_random_fixed_results.md)). A
  20-seed run then gave +5.25 [+3.25, +7.25]
  ([F17](results/f17_confirm_qwen_hard_random_fixed/analysis_preregistered.txt)). Absolute retention stays below
  10% in all of them, close to the floor.
- **Masking inside LoRA training adds nothing** to freezing the LoRA `A`
  matrix, which is a published method (LoRA-FA). See
  [the decomposition](docs/results/exact_decomposition_results.md).
- **With ER-ACE the total gain is null.** Selection is positive, but SlowHeat
  does not beat plain ER-ACE: -0.15 [-0.82, +0.52].
- **UPGD's utility score does worse than random** in this setting.
- **The gradient term may not be needed.** In BERT, ranking units by activation
  magnitude alone matched `|z * dL/dz|`. See
  [the criterion ablation](docs/results/criterion_ablation_results.md).

The [results index](docs/results/results_index.md) lists every run, including
the exploratory ones.

## The mechanism

SlowHeat scores each neuron by `|z * dL/dz|`, consolidates the scores at task
boundaries under a per-layer capacity budget, and masks the optimizer's final
update. It recombines known ingredients: first-order unit importance,
max-consolidation across tasks and per-unit plasticity. It is not presented as a
new importance measure.

- **Functional SlowHeat** is the mechanism above.
- **Functional DualHeat** adds FastHeat, a top-k divisive competition on
  activations.
- `DualHeatLinear` and `DualHeatMLP` are the historical API, kept for
  reproducibility.

## Earlier Split-MNIST confirmation

A runner audit on 2026-09-02 found that epoch-end evaluation entered eval mode
without restoring the learner's previous mode. SlowHeat sweeps without any
FastHeat method consequently accumulated functional importance only during the
first epoch of each stage. Any frozen Split-MNIST confirmation executed before
the correction is invalid and must not be reported. The correction preserves
the preregistered seeds, hyperparameters, endpoint and analysis. Two valid
post-correction confirmation runs are versioned; see
[`docs/protocols/confirmatory_protocol.md`](docs/protocols/confirmatory_protocol.md) and the
[experiment log](docs/results/split_mnist_experiment_log.md).

### Frozen confirmation result

The preregistered 20-seed contrast `slowheat_replay_hidden_beta_30_budget_0.25`
minus `replay` on Split-MNIST class-incremental:

| Metric | Replay | SlowHeat + Replay | Paired difference | p |
|---|---:|---:|---:|---:|
| **Final average accuracy** | 0.77040 | 0.77909 | **+0.00869** [+0.00293, +0.01445] | **0.0052** |
| Average forgetting | 0.27244 | 0.25781 | -0.01463 [-0.02207, -0.00718] | 0.00059 |
| Elapsed seconds | 3.036 | 5.828 | +2.792 | <1e-6 |

17 of 20 seeds favour SlowHeat on the primary endpoint; 18 of 20 on forgetting.
A second independent execution reproduced every scientific metric exactly;
only cost fields differ. Both runs record a dirty Git tree, so bit-for-bit
reproduction cannot be established from provenance alone. This confirms an
advantage over plain Replay on one benchmark — not over DER++, ER-ACE or
continual-learning baselines in general.

### Method versus method + DualHeat

The older dedicated MLP comparison is retained under its historical artifact
name, but it evaluates **Functional SlowHeat only** as an add-on to four
learners. It does not evaluate Functional DualHeat or the legacy
`DualHeatMLP` class.
Each learner is compared only with its own augmented counterpart, using the
same initialization, data, training/replay schedules and epoch budget.

```bash
python run_dualheat_pairs.py --datasets split_mnist --num-seeds 10 --device cpu
```

Run from the project root; no machine-specific paths or `PYTHONPATH` setup
are needed. This direct entry writes to `results/dualheat_pairs/split_mnist/`.
Add `--dry-run` to preview without training, or `--no-download` if the data is
already available. Reports store their source paths relative to the report
directory so the result tree can be moved to another machine. Multi-seed runs
also store `run_identity.json`; resume is accepted only when the requested
seeds, loader, configuration and source fingerprint still match. Older result
trees without this identity remain readable but are not resumed. Each seed also
stores `data_identity.json`, containing a hash of the exact task tensors used.

Alternatively, use the general protocol runner:

```bash
python run_all_tests.py --num-seeds 10 --sections dualheat-pairs --dry-run
python run_all_tests.py --num-seeds 10 --sections dualheat-pairs --device cpu --no-download
```

This opt-in section does not change the default suite or frozen confirmation.
It writes `pair_report.md`, `pair_report.json`, `pair_summary.csv` and
`pair_differences.csv` under `results/split_mnist_protocol/dualheat_pairs/`.
The report includes paired confidence intervals, accuracy p-values adjusted
for the four comparisons, negative results and observed runtime overhead.
See [the paired protocol](docs/protocols/dualheat_paired_protocol.md) for other MLP
datasets, reanalysis of saved results and interpretation limits.

SlowHeat maintains one importance value per output unit:

1. During backward it tracks normalized first-order utility
   `|z * dL/dz|`, not activation magnitude alone.
2. At a task boundary it consolidates utility into persistent evidence.
3. A layer-wise rank budget guarantees a minimum fraction of plastic neurons.
4. Factorized masks protect both the incoming row and outgoing columns of an
   important neuron.
5. `SlowHeatAdamW` or `SlowHeatSGD` applies the mask to both the final parameter
   delta and, by default, tensor-valued optimizer-state deltas.

The mechanism is not EWC. It does not use Fisher information, old-parameter anchors or a quadratic restoring penalty.

## Installation

```bash
python -m pip install -e .
```

Development dependencies, including the NLP packages the test suite needs:

```bash
python -m pip install -e '.[dev]'
```

Research notebook dependencies:

```bash
python -m pip install -e '.[research]'
```

The ready-to-run Split-MNIST class-incremental notebook is
`notebooks/functional_slowheat_split_mnist.ipynb`. It compares the complete
method at `beta = 10, 30, 100` with vanilla AdamW, exact hard-freeze, replay,
distillation and combined variants. It reports class-incremental and task-aware
matrices, locates classifier interference, plots the stability-plasticity
trade-off and aggregates ten paired seeds. It also compares 1, 5 and 10
epochs for replay and hidden-only SlowHeat + replay variants with lower beta,
larger plasticity budgets and paired differences against replay.

The same ten-seed protocol can be launched without Jupyter:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
PYTHONPATH=src:. python -m experiments.run_split_mnist_10seeds --device cpu
```

Per-seed outputs and `aggregate.csv` are written to
`results/split_mnist_10seeds/` by default.

The frozen independent-confirmation protocol and expanded baseline suite are
in `notebooks/split_mnist_confirmatory_suite.ipynb`. That notebook exposes
DER++, ER-ACE, A-GEM, EWC, SI, calibrated LwF, balanced replay,
equal-epoch/equal-example comparisons, early stopping and compute accounting
through one interface. Read `docs/protocols/confirmatory_protocol.md` before running it;
the notebook is committed without executed cells. Two executed confirmation
runs are versioned under `results/protocol_post_eval_fix*/confirmation/`.

The complete chronological record of Split-MNIST tests, statistical
conclusions and the meaning of structured method names such as
`slowheat_replay_hidden_beta_30_budget_0.25` is available in
`docs/results/split_mnist_experiment_log.md`.

## Minimal usage

```python
from dual_heater import SlowHeatAdamW, SlowHeatMLP

model = SlowHeatMLP(
    128, 64, 32, 10,
    slow_strength=3.0,
    plasticity_budget=0.25,
    protect_output=True,
)
optimizer = SlowHeatAdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-2,
    state_policy="follow_update",
)
optimizer.register_slow_heat_model(model)
```

For images, the same lifecycle is available through a true convolutional
network. Its adaptive pooling keeps the Conv→Linear channel mapping explicit:

```python
from dual_heater import SlowHeatAdamW, SlowHeatCNN

model = SlowHeatCNN(
    in_channels=3,
    num_classes=10,
    channels=(32, 64),
    pooled_size=(2, 2),
    slow_strength=3.0,
    plasticity_budget=0.25,
)
optimizer = SlowHeatAdamW(model.parameters(), lr=1e-3)
optimizer.register_slow_heat_model(model)
```

### How SlowHeat is implemented in BERT

For BERT sequence classification, install the optional NLP dependencies and
instrument a pretrained classifier without replacing its native attention
kernel:

```bash
pip install -e '.[nlp]'
```

```python
from dual_heater import (
    BertSlowHeatConfig,
    FastHeatConfig,
    SlowHeatAdamW,
    SlowHeatBertForSequenceClassification,
)

model = SlowHeatBertForSequenceClassification.from_pretrained(
    "google/bert_uncased_L-4_H-256_A-4",
    num_labels=150,
    ignore_mismatched_sizes=True,
    slowheat_config=BertSlowHeatConfig(
        fast_heat=FastHeatConfig(),
        protect_classifier=True,
        freeze_unbound_parameters=True,
    ),
)
trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
optimizer = SlowHeatAdamW(trainable, lr=5e-5, weight_decay=1e-2)
model.register_plasticity_masks(optimizer)
```

`SlowHeatBertForSequenceClassification` subclasses Hugging Face's
`BertForSequenceClassification`. It preserves the pretrained BERT computation
and adds training-time trackers and optimizer masks:

1. **FFN tracking.** FFN means *feed-forward network* (sometimes shortened to
   FF). It is the two-linear-layer MLP inside each Transformer block. BERT first
   expands the hidden representation with `intermediate.dense`, applies GELU,
   and projects it back with `output.dense`. SlowHeat observes the post-GELU
   activation and maintains one importance value per intermediate FFN unit.
2. **Attention tracking.** SlowHeat observes Q, K, V and the merged attention
   output without replacing the attention kernel. It reduces these signals to
   one importance value per attention head.
3. **Functional importance.** During backward, both trackers accumulate the
   normalized first-order utility `|z * dL/dz|`. Padding tokens are removed with
   the BERT attention mask. At a task boundary, `consolidate(strategy="max")`
   keeps persistent evidence from previous tasks.
4. **Factorized protection.** FFN importance masks producer rows in
   `intermediate.dense` and consumer columns in `output.dense`. Attention-head
   importance masks rows of Q/K/V and columns of the attention output
   projection. Extended presets can also cover embeddings, residual dimensions,
   LayerNorm, pooler and classifier.
5. **Optimizer-aware updates.** `SlowHeatAdamW` applies each mask to the complete
   AdamW parameter update, including weight decay, and by default to matching
   tensor-valued optimizer-state changes. This avoids treating raw-gradient
   scaling as an effective learning-rate change under AdamW.

#### What beta means

`slow_strength` is beta (`β`), the strength of **soft** protection. After
importance has been normalized into `slow_heat` in `[0, 1]`, the update factor
for a protected unit is:

```text
plasticity_scale = 1 / (1 + beta * slow_heat)
```

`β = 0` leaves the native update unchanged. Increasing `β` makes important
units change less: when `slow_heat = 1`, beta 3 keeps `1/4` of the native
update, beta 10 keeps `1/11`, and beta 30 keeps `1/31`. Beta is not the optimizer
learning rate; it is a per-unit protection multiplier applied after AdamW has
formed its update. In **hard** mode, selected units receive scale zero and beta
does not set their residual update. `plasticity_budget` is separate from beta:
it guarantees the fraction of units left available for learning the new task.

The default FFN+attention diagnostic tracks only those two unit families and
leaves unrelated parameters trainable. In the separate closed-mask protocol,
every trainable parameter is covered by a SlowHeat mask: embeddings, both
LayerNorm families, the pooler and unbound output biases are frozen, while the
classifier is explicitly tracked and masked. FastHeat, when enabled, is applied
after GELU and before the FFN output projection.

`save_pretrained()` stores the complete SlowHeat/FastHeat protocol in
`config.json`. `from_pretrained()` reconstructs it when omitted and rejects an
explicitly incompatible protocol. Schema-v1 SlowHeat checkpoints predate this
metadata and require explicit migration rather than silent loading.

The CLINC150 runner uses ten domain tasks, a fixed 150-way head, unseen-logit
masking, class-balanced replay and stage checkpoints. Calibration writes no
test metrics and freezes its selection before the final run:

```bash
python -m experiments.split_clinc150 --calibrate --device cuda \
  --output-dir results/bert_clinc150_pilot

python -m experiments.split_clinc150 --device cuda \
  --frozen-manifest results/bert_clinc150_pilot/frozen_slowheat_manifest.json \
  --batch-size 8 --replay-batch-size 8 \
  --methods replay slowheat_replay \
  --output-dir results/bert_clinc150_mini
```

Add `--bert-base` to the second command to apply the same frozen
hyperparameters to BERT-base. Exact LoRA controls are selected with
`--methods lora_replay slowheat_lora_replay`. These are executable protocols,
not completed efficacy results. See
[`docs/mechanisms/functional_slowheat_transformers.md`](docs/mechanisms/functional_slowheat_transformers.md).
For GPUs near 12 GB, start BERT-Mini with batches of 8+8 and BERT-base with
2+2; the runner explicitly releases model hooks and the CUDA cache between
methods.

The CLINC150 runner exposes the matched closed-mask pair
`slowheat_bound` versus `dualheat`, plus replay variants
`slowheat_bound_replay` versus `dualheat_replay`. FastHeat parameters are
reachable through `--fast-decay`, `--fast-strength` and `--fast-threshold`.

### Completed BERT SlowHeat diagnostics

Three validation-only diagnostics are complete on the first two CLINC150
domains. The ten-seed mechanism study shows that SlowHeat was implemented
successfully and improves over standard sequential BERT in this protocol:

| Condition | Final average accuracy | Gain over vanilla | T1 forgetting |
|---|---:|---:|---:|
| BERT vanilla | 48.47% | — | 90.90 pp |
| SlowHeat beta 3 | 51.75% | +3.28 pp | 83.63 pp |
| SlowHeat beta 10 | 59.65% | +11.18 pp | 67.20 pp |
| SlowHeat beta 30 | 66.05% | +17.58 pp | 53.47 pp |
| SlowHeat learned hard | 71.38% | +22.92 pp | 41.03 pp |

Beta 10, beta 30 and learned hard beat vanilla in all 10 paired seeds; beta 3
did so in 9/10. Learned hard protection also retained T1 better than matched
random hard masks in all 10 seeds, and its protected parameter drift was exactly
zero. This demonstrates functional BERT integration and an informative ranking.

The stronger claim against replay did not pass. At 20 stored examples per class,
hard SlowHeat+replay lost 0.83 percentage points of final average accuracy to
replay and took about 2.21x as long. At the predeclared one-example primary
budget, it gained 2.17 points of final average accuracy but lost 3.67 points of
T2 acquisition, violating the 2-point acquisition gate. Budgets 5 and 10 did
not provide a consistent alternative.

The current conclusion is therefore specific: SlowHeat outperformed standard
sequential BERT in the completed two-task diagnostic, but did not demonstrate an
acceptable advantage over replay. The full protocol, paired contrasts,
provenance limitations and primary artifact paths are documented in
[`docs/results/bert_slowheat_diagnostic_results.md`](docs/results/bert_slowheat_diagnostic_results.md).
The three executable runners remain available under
`experiments.bert_slowheat_diagnostic`,
`experiments.bert_slowheat_replay_diagnostic` and
`experiments.bert_slowheat_replay_budget_diagnostic`.

Enable the local read-only live dashboard by adding telemetry to the training
command:

```bash
python -m experiments.split_clinc150 --device cuda \
  --seeds 11 --batch-size 4 --replay-batch-size 4 \
  --methods replay slowheat_replay --telemetry --telemetry-every 10 \
  --output-dir results/bert_mini_live
```

In a second terminal, serve the recorded run on localhost:

```bash
python -m experiments.live_dashboard \
  --run-dir results/bert_mini_live --port 8765
```

Then open `http://127.0.0.1:8765`. The viewer can be started before, during or
after training and never sends commands back to the experiment. See
[`docs/tooling/live_dashboard.md`](docs/tooling/live_dashboard.md).

After each task:

```python
model.consolidate(strategy="max")
```

Available experimental consolidation strategies:

- `max`: elementwise maximum across task statistics;
- `mean`: running mean across task statistics;
- `sum`: unnormalized accumulated importance.

Replay can also let each learner rank which training images enter its episodic
memory. The `first`, `loss`, `representative` and `hybrid` policies work with
both MLP and CNN backbones; no-memory controls remain available through
`vanilla` and hidden-only SlowHeat. See
[the replay-selection protocol](docs/mechanisms/replay_selection.md) for configuration,
the ten-seed visual sweep and task-boundary checkpoint behavior.

The persistent evidence is converted to a `[0, 1]` protection vector after
each consolidation, so at least `plasticity_budget` of every layer remains
unprotected. `adapt_capacity()` can update that budget from a separately held
out validation acquisition score. Test-set scores must not drive the controller.

See `docs/mechanisms/functional_slowheat.md` for the method contract.

## Why optimizer-aware masking is necessary

The legacy implementation multiplied raw gradients by:

```text
1 / (1 + beta * slow_heat)
```

That directly scales an update only for simple SGD-like cases. Adam and AdamW normalize gradients through first and second moments, so a persistent multiplicative gradient factor can largely cancel. AdamW’s decoupled weight decay can also move a parameter independently of raw-gradient masking.

The corrected optimizers:

1. compute the native optimizer-update semantics;
2. apply the plasticity mask to the final parameter delta, including weight
   decay;
3. make tensor-valued moment updates follow the same mask when configured.

Mask `1` preserves the native update. Mask `0` blocks it.

With the default `state_policy="follow_update"`, tensor-valued moment deltas
are interpolated by the same mask as the parameter delta. The ablation
`state_policy="native"` retains the previous behavior in which moments evolve
from the native optimizer trajectory.

See `docs/mechanisms/optimizer_semantics.md`.

## Metrics

`dual_heater.metrics.compute_cl_metrics` consumes a stage-by-task accuracy matrix `A[t,k]`.

It reports:

- final average accuracy;
- peak-based average forgetting over old tasks;
- diagonal-based backward transfer;
- forward transfer using pretraining scores minus random/chance baselines;
- forgetting per old task.

The API validates matrix shape, finitude and accuracy range `[0,1]`.

## Reproducible synthetic protocol

The canonical synthetic runner is class-incremental with one shared output
head. Inference receives no task ID, but SlowHeat receives oracle task-boundary
events to call `consolidate()`. Logits for future classes are masked during
training and evaluation, leaving their classifier rows untouched until their
classes arrive:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
PYTHONPATH=src:. python -m experiments.synthetic_cl \
  --config configs/synthetic_smoke.json \
  --output-dir results/synthetic_smoke
```

Methods receive:

- identical trainable parameter initialization;
- identical generated data and splits;
- identical minibatch schedules;
- the same evaluation points.

A serial multi-seed runner is available:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
PYTHONPATH=src:. python -m experiments.multi_seed \
  --config configs/synthetic_ablation_pilot.json \
  --seeds 11 22 33 \
  --output-dir results/synthetic_ablation_pilot
```

See `docs/protocols/reproducibility.md`.

## Diagnostic pilot

A tiny three-seed CPU pilot was used to validate the previous activation-based
implementation and expose confounds. It is historical diagnostic evidence and
must not be presented as a result of Functional SlowHeat.

Main observation:

- optimizer-aware MAX reduced measured forgetting;
- final average accuracy dropped substantially;
- the result is a stability-plasticity trade-off, not a general improvement;
- vanilla showed little forgetting and positive backward transfer, so the pilot has a forgetting floor and is not suitable for efficacy claims.

The SGD and reduced-learning-rate variants in this pilot are diagnostics, not fair tuned comparisons. The current SGD comparison lacks matched `vanilla_sgd` and `slowheat_none_sgd` controls. MAX, mean and sum also require separate calibration of effective protection strength.

See `docs/results/synthetic_ablation_pilot.md`.

## Known limitations

- Confirmatory evidence covers small models and few datasets: an MLP on
  Split-MNIST and Permuted-MNIST, a 4-layer BERT on two-task CLINC150 streams
  and Qwen2.5-0.5B on a ten-task CLINC150 stream. Split-CIFAR-10 and Split-CIFAR-100 ten-seed aggregates exist
  under `results/split_mnist_protocol/` and `results/dualheat_pairs/`, but they
  are exploratory and not yet analysed in the documentation.
- Replay, DER++, ER-ACE, A-GEM, EWC, SI, MAS and calibrated LwF are implemented in
  the shared Split-MNIST/visual runner, but they have not all received
  method-specific tuning or independent replication. UCB, HAT, NAI,
  SLNID and joint-training controls are not implemented.
- The output classifier is protected by default, but classifier expansion and
  alignment have not yet been evaluated on a standard benchmark.
- The pilot uses only three seeds and a simple Gaussian dataset.
- The superseded synthetic pilot is archived under
  `artifacts/synthetic_ablation_pilot/`. Existing exploratory outputs under
  `results/` remain versioned as historical evidence, while new generated
  results are ignored. Current runners write `environment.json` with package,
  Python, platform and Git provenance alongside new outputs.
- Generic LoRA output masking does not guarantee independent protection of every
  output because `lora_A` is shared across outputs. The exact BERT variant avoids
  this ambiguity by freezing `A`, adapting producer projections only and masking
  rows of `B`.
- The forward inhibition mechanism is a train-only regularizer; evaluation uses the uninhibited function.
- Runtime and memory scalability have not been established. Persistent
  importance state is per unit; masked AdamW removed retained snapshots but
  still creates short-lived parameter-scale moment temporaries.
- The adaptive capacity API requires a held-out validation signal; the
  synthetic runner currently uses a fixed predeclared budget to avoid test
  leakage.
- Functional importance is first-order and local. It is scale-invariant under
  reciprocal homogeneous-neuron reparameterization, but it is not a causal or
  second-order importance oracle.

## Safe claims

Supported:

- raw-gradient scaling is not equivalent to final-update scaling under AdamW;
- the corrected wrappers mask the complete AdamW/SGD parameter delta and can
  make tensor-valued optimizer state follow that mask;
- `|z * dL/dz|` passes a reciprocal ReLU reparameterization test and assigns
  zero utility to a dead ReLU unit;
- factorized registration protects output rows and downstream input columns;
- capacity budgeting enforces a minimum realized plastic fraction;
- the synthetic runner pairs initialization and minibatches;
- a tiny diagnostic pilot exposed a stability-plasticity trade-off;
- in a two-task BERT/CLINC150 diagnostic, SlowHeat improved final average
  accuracy over sequential BERT, while replay comparisons exposed an
  acquisition-retention trade-off;
- choosing units by importance beat a fixed random choice of the same size in
  all five preregistered MLP contrasts and all five BERT domain pairs;
- in the frozen 20-seed Split-MNIST confirmation, SlowHeat+Replay beat Replay
  by +0.87 p.p. final accuracy (p = 0.0052) and reduced forgetting by 1.46 p.p.
  (p = 0.00059), at roughly 1.9x the wall-clock time.

Not supported:

- a general reduction of forgetting by 34%;
- superiority to continual-learning baselines in general. SlowHeat was tested as
  an add-on to Replay, DER++ and ER-ACE, and did not improve on ER-ACE;
- a stable selection effect in Qwen, where one of the replications failed;
- novelty of MAX consolidation by itself;
- guaranteed convergence, specialization or neuron recruitment;
- validated effectiveness across other Transformer architectures, datasets,
  real-world tasks or a full CLINC150 task sequence.

## Project structure

```text
src/dual_heater/
  dual_heat.py       legacy DualHeat mechanism
  fast_heat.py       normalized activation gate and online FastHeat state
  slow_heat.py       SlowHeat linear/conv layers and consolidation
  transformer.py     FFN and per-head functional-importance trackers
  bert.py            optional BERT instrumentation and exact LoRA integration
  lora.py            experimental LoRA adaptation
  optim.py           optimizer-aware update masking
  metrics.py         continual-learning metrics
  _layers.py         shared activation and MLP validation helpers

experiments/
  functional_dualheat.py        pilot, frozen manifest and 13-method reports
  split_clinc150.py              BERT/CLINC150 calibration and paired benchmark
  live_telemetry.py              append-only events and full Heat snapshots
  live_dashboard.py              localhost-only read-only telemetry server
  live_dashboard.html            responsive browser dashboard
  lpr.py                         LPR covariance preconditioner
  split_mnist.py                 shared benchmark and baseline engine
  split_mnist_suite.py           fairness, ablations and orchestration
  confirmatory_split_mnist.py    frozen confirmation entry point
  visual_generalization.py       Permuted-MNIST and Split-CIFAR adapters
  synthetic_cl.py                deterministic synthetic benchmark
  multi_seed.py                  serial synthetic aggregation
  provenance.py                  environment and Git metadata for new runs

tests/               unit and integration tests
docs/                method contracts, protocols and experiment records
notebooks/           interactive experiment entry points
article/_archive/manuscript_functional_slowheat.md technical manuscript draft
```

Documentation entry points:

- `docs/mechanisms/functional_slowheat.md`: method contract;
- `docs/mechanisms/functional_slowheat_transformers.md`: BERT placement, exact LoRA and
  future Transformer extensions;
- `docs/tooling/live_dashboard.md`: real-time BERT/SlowHeat telemetry and local viewer;
- `docs/mechanisms/optimizer_semantics.md`: masking and checkpoint semantics;
- `docs/protocols/confirmatory_protocol.md`: frozen confirmation and baseline suite;
- `docs/protocols/split_cifar.md`: exact Split-CIFAR-10/100 protocol;
- `docs/protocols/reproducibility.md`: synthetic protocol;
- `docs/results/split_mnist_experiment_log.md`: chronological experimental record;
- `docs/audits/project_methods_and_results.md`: catalog and analysis of the external
  exploratory result export;
- `docs/results/synthetic_ablation_pilot.md`: superseded diagnostic pilot.

## Verification

The complete protocol from
`notebooks/split_mnist_confirmatory_suite.ipynb` can be executed without
Jupyter. Preview every section, method, seed and output path without training:

```bash
python run_all_tests.py --num-seeds 10 --dry-run
```

Run every compatible method on every dataset/stream in the project:

```bash
python run_all_tests.py --num-seeds 10 --all-datasets-all-methods --device cpu --no-download
```

This selects the synthetic benchmark plus Split-MNIST, Permuted-MNIST,
Split-CIFAR-10 and Split-CIFAR-100. It runs all 11 synthetic methods on the
synthetic stream and all 32 visual methods on each visual stream.
`--num-seeds` is required and generates that many distinct, reproducible
pseudorandom secondary seeds. The synthetic runner is CPU-only.

Run the complete confirmatory, baseline, fairness, ablation, DER++, Split-MNIST
generalization, Permuted-MNIST, Split-CIFAR-10 and Split-CIFAR-100 protocol.
This command does not run pytest:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_all_tests.py --num-seeds 10 --device cpu
```

Runs resume matching completed seeds by default. Use `--sections` to execute a
subset, for example the separate SlowHeat+DER++ comparison:

```bash
python run_all_tests.py --num-seeds 10 --sections slowheat-derpp
```

The CIFAR streams can also be run independently. By default, torchvision
downloads their data under `data/`:

```bash
python run_all_tests.py --num-seeds 10 --sections split-cifar10 split-cifar100
```

Split-CIFAR-10 uses five Class-IL tasks with two classes each;
Split-CIFAR-100 uses ten Class-IL tasks with ten classes each. Evaluation does
not receive a task ID. Images are normalized and flattened for the repository's
paired MLP engine, so these runs test harder visual streams but are not CNN
benchmarks. See [`docs/protocols/split_cifar.md`](docs/protocols/split_cifar.md) for the exact
protocol.

The small real-CNN pilot is a separate, opt-in section so it cannot alter the
historical flattened-MLP runs:

```bash
PYTHONPATH=src:. python run_all_tests.py \
  --num-seeds 3 \
  --sections split-cifar10-cnn \
  --device cuda
```

It runs the five original CNN controls plus three normal/SlowHeat pairs:
`lpr`/`slowheat_lpr`,
`classifier_expander`/`slowheat_classifier_expander`, and
`scroll`/`slowheat_scroll`. Use `--dry-run` to inspect the exact protocol
without downloading or training.

The SCROLL paper assumes a suitably pre-trained representation. To keep this
small runner self-contained, both paired SCROLL variants use task 0 as an
explicit representation bootstrap, followed by accumulated ridge-regression
statistics and replay-only representation adaptation. This is a documented
benchmark adaptation, not a claim of exact reproduction of pretrained SCROLL.

The Functional DualHeat protocol calibrates FastHeat on validation only and
freezes the selected configuration:

```bash
python run_all_tests.py \
  --num-seeds 10 \
  --sections functional-dualheat-pilot \
  --device cuda --run-unit-tests
```

See [the Functional SlowHeat and DualHeat contract](docs/mechanisms/functional_slowheat.md) for the
gate equation, placement, fixed seeds, calibration rule and paired contrasts.

After the pilot, run the preselected CNN stability/plasticity sweep with ten
paired seeds:

```bash
PYTHONPATH=src:. python run_all_tests.py \
  --num-seeds 10 \
  --sections split-cifar10-cnn-sweep \
  --device cuda
```

This separate section crosses destination-only and hidden-only protection with
`beta={3,10}` and plasticity budget `{0.50,0.75}`. Its artifacts are written to
`results/split_mnist_protocol/split_cifar10_cnn_sweep/`.

Each visual all-methods section runs all 32 methods implemented or explicitly
configured by the project, including vanilla, the SlowHeat controls and beta
variants, Replay, distillation, DER++, ER-ACE, A-GEM, EWC, SI, calibrated LwF,
fairness controls and the executable ablations. Use `--dry-run` to inspect the
exact ordered list before starting this computationally expensive suite.
Completed ten-seed Split-CIFAR-10 and Split-CIFAR-100 aggregates are versioned
under `results/split_mnist_protocol/` and `results/dualheat_pairs/`; they are
exploratory and carry no preregistration.

Unit/integration tests are optional and only run when explicitly requested
with `--run-unit-tests`.

Progress is recorded in
`results/split_mnist_protocol/benchmark_index.json`.

The complete default protocol is computationally expensive: it contains 20
frozen confirmatory seeds plus repeated ten-seed secondary analyses.

Individual verification commands remain available:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=src:. pytest -q -p no:cacheprovider

ruff check .
```

On Windows, separate the `PYTHONPATH` entries with `;` instead of `:`.

## Manuscript

The current draft is being written on the
[`paper/icml-draft`](https://github.com/ArthurFachel/dual-heater-mlp/tree/paper/icml-draft/article/icml)
branch. The earlier technical draft is archived at
`article/_archive/manuscript_functional_slowheat.md`.
