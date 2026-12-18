# Understanding Learnable Structure in Robot Learning with Epiplexity

Code and results for the paper.

![headline](results/figures/headline.png)

## The question

Most robot policies today turn continuous actions into tokens. The simplest way is to cut each action
dimension into K equal bins and predict which bin comes next. But how fine should the bins be? Too
coarse, and we throw away detail the robot needs. Too fine, and we spend the model's effort on detail
that is just noise.

Epiplexity (Finzi et al., 2026) gives a way to ask this directly. It measures how much structure a
model with a limited budget can actually learn from the data. So here we tokenize LIBERO robot
demonstrations at many resolutions, from 8 to 4,096 bins per dimension, and measure how much a small
transformer can learn from each.

## What we found

**1. Epiplexity peaks at a middle resolution** (panel a). With very coarse bins there is little
structure left to learn. With very fine bins, the structure is there, but the model cannot extract it
in time. In between there is a peak, at a resolution we call K\*.

**2. Bigger models peak at finer bins** (panel b). The peak is not a property of the data alone; it
depends on who is looking.

| Model size | 29K | 106K | 607K | 1.8M | 3.2M |
|---|---|---|---|---|---|
| Bins at the peak (K\*) | 32 | 64 | 256 | 512 | 1024 |

Three more sizes that we trained later, with new seeds, fall right in line (61K → 32, 345K → 128,
944K → 256). Across all seven sizes with a clear peak, the peak grows as a power law in the model size N,
**K\* ∝ N^0.69**.

**3. Longer training does the same** (panel c). Keeping the model and the data fixed, and only
changing how many training steps the model gets in one pass, moves the peak to finer bins too.

| Model size | 455 training steps | 1,822 steps | 7,288 steps |
|---|---|---|---|
| 106K | 16 | 64 | 128 |
| 607K | 64 | 256 | 512 |

In other words, the resolution at which a model can still learn something is set by its compute
budget, and both size and training time count.

**Is the peak real?** Finer bins also mean a bigger output layer and fewer examples per bin, and
either could make a fake peak. To check, we also train every model on *shuffled* actions: same bins,
same sizes, but with the link between what the robot sees and what it does destroyed. The shuffled
data never shows a comparable peak, and subtracting it leaves every peak exactly where it was.

**Does it depend on how we measure epiplexity?** Our main estimate (prequential coding) is the cheap
one, and it is only a heuristic. Finzi et al. also give a stricter one, *requential coding*: a teacher
learns from the real data, a student learns only from the teacher's samples, and epiplexity is the
total KL between the two over training. This is an actual code, so it is a true upper bound. It costs
several times more, so we ran it on three model sizes (2 seeds, both minus the shuffled control):

![requential](results/figures/requential.png)

| Model size | 29K | 106K | 607K |
|---|---|---|---|
| Bins at the peak (prequential) | 32 | 64 | 256 |
| Bins at the peak (requential) | 32 | 64 | 128 |

Requential coding gives the same shape: a peak in the middle that moves to finer bins as the model
grows. It is also about 1.7× smaller, which matches what Finzi et al. found.

## How we measure it

- **Data.** LIBERO-90 (4,500 demonstrations, 669k steps) for training, and LIBERO-10 (tasks never
  seen in training) for measuring action error. The robot's state is 15 numbers (end-effector
  position and orientation, gripper opening, joint angles) and its action is 7 numbers in [-1, 1].
- **Model.** A small causal transformer that sees the last 10 steps and predicts the 7 action tokens
  of each step. We change its width and depth to get sizes from 29K to 3.2M parameters (not counting
  the input and output layers, which grow with the number of bins).
- **Epiplexity.** The model goes through the data once and predicts each batch *before* learning from
  it. Early on, its predictions are bad; by the end, they are good. The area between the two, summed
  over the whole pass, is the structure it learned: S_T. We don't count the easy part, learning how
  often each bin is used. This is *prequential* coding; `estimation/requential.py` gives the stricter
  *requential* estimate.
- Every number is an average over 3 seeds.

## Next steps

- **Picking K for a policy.** The tokenization that gives the lowest action error is coarser (16–64
  bins) than the peak. Epiplexity counts all learnable structure, including detail that doesn't help
  the robot act, so a task-specific version is the natural next step.
- **Data with known noise.** On synthetic trajectories, adding noise lowered epiplexity but did not
  move the peak. We don't yet know why.
- **Images and other datasets.** Here the model only sees the robot's own state.

## Repository

```
data/          download LIBERO, make synthetic data
model/         binning, data windows, the transformer
estimation/    epiplexity from the loss curve; one training run
experiments/   one script per experiment
results/       raw/ (one JSON per run), figures/, and the scripts that make the tables and figures
```

| File | What it does |
|---|---|
| `data/prepare_libero.py` | Downloads LIBERO and keeps only states and actions |
| `data/make_synthetic.py` | Synthetic trajectories with a known noise level |
| `model/tokenize.py` | Cuts each action dimension into `n_bins` bins |
| `model/windows.py` | 10-step windows, never crossing episodes |
| `model/policy.py` | The transformer |
| `estimation/prequential.py` | Epiplexity from the online loss |
| `estimation/train.py` | One run (bins, model size, seed) → one JSON |
| `estimation/requential.py` | Teacher and student, both estimates from one run |
| `experiments/model_size.sh` | Eight model sizes, each with a shuffled-action control |
| `experiments/training_steps.sh` | 455 / 1,822 / 7,288 training steps at a fixed size |
| `experiments/requential.sh` | Requential vs. prequential, three sizes with shuffled controls |
| `experiments/synthetic.sh` | Synthetic data |
| `results/tables.py` | Prints the tables above and the power-law fit |
| `results/make_figures.py` | Both figures |

Each run is saved as `results/raw/<experiment>/bins<n>_seed<s>.json`, where the folder says what
the experiment varies:

| Folder | What it holds |
|---|---|
| `model_size_106K/` | The 106K-parameter model, every bin count and seed |
| `model_size_106K_shuffled/` | The same, trained on shuffled actions |
| `training_steps_106K_455/` | The 106K model trained for 455 steps in one pass |
| `requential_106K[_shuffled]/` | Both estimates from the teacher–student runs |
| `synthetic_noise_0.016/` | Synthetic data with noise σ = 0.016 |

In each JSON, `epiplexity_bits` is the number reported everywhere above; `heldout_mse` is the
action error on LIBERO-10.

## Reproducing

```bash
pip install -r requirements.txt
python -m data.prepare_libero --suite libero_90
python -m data.prepare_libero --suite libero_10

bash experiments/model_size.sh
bash experiments/training_steps.sh
bash experiments/requential.sh

python results/tables.py
python results/make_figures.py
```

One run, e.g. the 106K model with 64 bins:

```bash
python -m estimation.train --bins 64 --batch 32 --width 64 --depth 2 --out results/raw/model_size_106K
```
