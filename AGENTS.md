# AGENTS.md — Matrix-Game-mlx

Fork of [SkyworkAI/Matrix-Game](https://github.com/SkyworkAI/Matrix-Game) adding native
Apple MLX inference. Upstream code stays as is; each MLX port is an additive sibling
directory that mirrors its upstream counterpart:

| Directory | What | Agent instructions |
|---|---|---|
| `Matrix-Game-3/`, `Matrix-Game-4/` (and 1, 2) | upstream PyTorch code, untouched | — |
| `Matrix-Game-3-mlx/` | MLX port of Matrix-Game-3.0 | [Matrix-Game-3-mlx/AGENTS.md](Matrix-Game-3-mlx/AGENTS.md) |
| `Matrix-Game-4-mlx/` | MLX port of Matrix-Game-4.0 (CLI, racing game, online serve, Apple presets) | [Matrix-Game-4-mlx/AGENTS.md](Matrix-Game-4-mlx/AGENTS.md) |

Work from the port directory you change and read its `AGENTS.md` first.

## Repo-wide rules

- **This repo only.** PRs, pushes and `gh` calls target `dgrauet/Matrix-Game-mlx`, never the
  fork parent (`gh` defaults to it in a fresh clone: `gh repo set-default
  dgrauet/Matrix-Game-mlx`). The `upstream` remote is fetch-only, for diffing upstream code.
- **Correctness first**: every module is validated numerically against the PyTorch
  reference before it counts as done; port bottom-up.
- **Upstream syncs** are their own PR (`feat(mg4): sync with upstream <sha>`), with the parity
  fixtures regenerated against the new upstream commit.
- Converted weights come from [mlx-forge](https://github.com/dgrauet/mlx-forge) (recipes
  `matrix_game_3_0`, `matrix_game_4_0`); a port pins the Hub revision it was validated on.
- `main` takes squash-merged PRs with Conventional Commit titles; everything in the repo is
  in English.

## MLX pitfall seen here

bf16 `conv2d` on Metal loses precision on some kernel shapes (TAEHV `decoder.8`, 3×3
256→128: 3e-2 rel L2 vs 1.7e-3 for torch bf16). When a bf16 conv net fails parity, test each
conv alone in bf16 and in fp32-rounded-to-bf16 before suspecting the port logic; the fix in
`Matrix-Game-4-mlx/matrix_game_mlx/inference/taehv.py` computes in fp32 and rounds the output once.
