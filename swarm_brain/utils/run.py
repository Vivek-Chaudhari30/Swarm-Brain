"""Run directory bookkeeping: resolved config, git provenance, metric loggers."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def git_info(repo: Path | None = None) -> dict[str, str]:
    """Commit hash, dirty flag and diff stat of the repo containing this package (best effort)."""
    repo = repo or Path(__file__).resolve().parents[2]

    def run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD") or "unknown",
        "dirty": str(bool(status)),
        "diff_stat": run("diff", "--stat"),
    }


def save_run_metadata(run_dir: Path, cfg: DictConfig) -> None:
    """Write ``config.yaml`` (resolved) and ``git.txt`` into ``run_dir``."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    info = git_info()
    (run_dir / "git.txt").write_text(
        f"commit: {info['commit']}\ndirty: {info['dirty']}\n\n{info['diff_stat']}\n"
    )


class MetricLogger:
    """TensorBoard writer plus optional wandb, behind one ``log(dict, step)`` call."""

    def __init__(self, run_dir: Path, cfg: DictConfig) -> None:
        self.tb = None
        self.wandb: Any = None
        if cfg.logging.tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.tb = SummaryWriter(log_dir=str(run_dir))
        if cfg.logging.wandb:
            import wandb  # optional dependency: pip install -e ".[wandb]"

            self.wandb = wandb.init(
                project=cfg.logging.wandb_project,
                name=run_dir.name,
                dir=str(run_dir),
                config=OmegaConf.to_container(cfg, resolve=True),  # type: ignore[arg-type]
            )

    def log(self, metrics: dict[str, float], step: int) -> None:
        if self.tb is not None:
            for k, v in metrics.items():
                self.tb.add_scalar(k, v, step)
        if self.wandb is not None:
            self.wandb.log(metrics, step=step)

    def close(self) -> None:
        if self.tb is not None:
            self.tb.close()
        if self.wandb is not None:
            self.wandb.finish()
