# PrT-Flow: Probability-Tractable Flow Matching for Reinforcement Learning

- **Paper:** [arXiv:2610.17667](https://arxiv.org/abs/2610.17667)
- **Checkpoints:** [Hugging Face (`Sunlight-Zero/prt-flow-models`)](https://huggingface.co/Sunlight-Zero/prt-flow-models)

Official training and evaluation code for PrT-Flow (JTT/RQS) and baselines (Flow-G, Flow-T, Vanilla SAC) on OGBench Cube-Triple T4, Robomimic Lift/Can (MH), and Gymnasium MuJoCo v4 (`ant`, `halfcheetah`, `hopper`, `humanoid`, `walker2d`).

## Installation

Linux with Conda and Python 3.11 (tested with PyTorch 2.5.1, TorchRL 0.6.0, TensorDict 0.6.2, NumPy 1.26.4):

```bash
conda create -n prt-flow python=3.11 -y
conda activate prt-flow
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e '.[ogbench,robomimic,test]'
```

- For CPU-only evaluation, replace `cu121` with `cpu`. For MuJoCo v4 only, `python -m pip install -e .` is sufficient.
- **Robomimic (Lift/Can)** requires MuJoCo 2.1.0 (`$HOME/.mujoco/mujoco210`) and native build libraries (`sudo apt-get install build-essential cmake patchelf libosmesa6-dev libgl1-mesa-dev libglfw3 libglew-dev`):

```bash
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export LD_LIBRARY_PATH="$MUJOCO_PY_MUJOCO_PATH/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_PY_FORCE_CPU=1
export MUJOCO_GL=osmesa
```

## Prepare Data

Download and prepare offline datasets under `data/` (MuJoCo v4 trains online and needs no dataset preparation):

```bash
./scripts/prepare_data.sh cube-triple
./scripts/prepare_data.sh lift
./scripts/prepare_data.sh can
```

## Evaluate a Checkpoint

Download checkpoints from [Sunlight-Zero/prt-flow-models](https://huggingface.co/Sunlight-Zero/prt-flow-models) and run:

```bash
python -m dp_modified.scripts.eval \
  --checkpoint /path/to/model.pt \
  --output-dir runs/eval-cube \
  --evaluation task --execution eager \
  --set collector.device=cpu --set evaluation.n_vis=0
```

- For **Lift** or **Can**, add `--robomimic-hdf5 data/robomimic/<task>/low_dim_v141.hdf5`.
- For CUDA evaluation, use `--execution saved --set collector.device=cuda:0`.

## Train

Recipes live under `configs/<task>/<method>.yaml`. Launch training with `./scripts/train.sh`:

```bash
./scripts/train.sh cube-triple prt-flow --output-dir runs/cube-prt-flow
./scripts/train.sh cube-triple flow-g --output-dir runs/cube-flow-g
./scripts/train.sh cube-triple flow-t --output-dir runs/cube-flow-t
./scripts/train.sh cube-triple vanilla-sac --output-dir runs/cube-vanilla-sac

./scripts/train.sh lift prt-flow --output-dir runs/lift-prt-flow
./scripts/train.sh can prt-flow --output-dir runs/can-prt-flow
./scripts/train.sh ant prt-flow --output-dir runs/ant-prt-flow
```

- Override any option via `--set key=value` (e.g., `--set collector.device=cuda:0`, `--set seed=0`).
- Validate a config without loading data or simulators:
  `python -m dp_modified.scripts.train_rl --config configs/cube-triple/prt-flow.yaml --check-config-only`

## Credits

Flow-G and Flow-T follow Zhang et al., *SAC Flow: Sample-Efficient Reinforcement Learning of Flow-Based Policies via Velocity-Reparameterized Sequential Modeling* ([project page](https://sac-flow.github.io/)).
