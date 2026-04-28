#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tyro

from baselines.saferllib_saclag.common import (
    config_to_dict,
    create_output_dir,
    ensure_repo_paths,
    evaluate_model,
    import_upstream_components,
    load_model,
    load_vecnormalize_template,
    make_vec_env,
    save_json,
)
from baselines.saferllib_saclag.config import SaferlLibSACLagEvalConfig


def _resolve_checkpoint_from_run_dir(run_dir: Path) -> tuple[Path, Path | None]:
    final_model = run_dir / "final_model.zip"
    if final_model.exists():
        vec_path = run_dir / "vecnormalize.pkl"
        return final_model.resolve(), vec_path.resolve() if vec_path.exists() else None

    periodic_candidates = sorted(
        run_dir.glob("periodic_eval/step_*/model_checkpoint.zip"),
        key=lambda p: p.stat().st_mtime,
    )
    if periodic_candidates:
        model_path = periodic_candidates[-1].resolve()
        step_dir = model_path.parent
        step_vec = step_dir / "vecnormalize.pkl"
        run_vec = run_dir / "vecnormalize.pkl"
        if step_vec.exists():
            return model_path, step_vec.resolve()
        if run_vec.exists():
            return model_path, run_vec.resolve()
        return model_path, None

    raise FileNotFoundError(
        f"No final_model.zip or periodic_eval/model_checkpoint.zip found under run dir: {run_dir}"
    )


def _resolve_model_path(cfg: SaferlLibSACLagEvalConfig) -> tuple[Path, Path | None]:
    output_root = Path(cfg.output_root).resolve()
    raw_model = str(cfg.model_path).strip()
    if raw_model and raw_model.lower() != "latest":
        raw_path = Path(raw_model).resolve()
        if raw_path.is_dir():
            model_path, inferred_vec = _resolve_checkpoint_from_run_dir(raw_path)
        else:
            model_path = raw_path
            inferred_vec = (model_path.parent / "vecnormalize.pkl").resolve() if (model_path.parent / "vecnormalize.pkl").exists() else None
    else:
        final_candidates = sorted(
            output_root.glob("saclag_seed*/final_model.zip"),
            key=lambda p: p.stat().st_mtime,
        )
        if cfg.latest_run_name:
            run_dir = output_root / cfg.latest_run_name
            if run_dir.exists():
                model_path, inferred_vec = _resolve_checkpoint_from_run_dir(run_dir)
            else:
                raise FileNotFoundError(f"Requested latest_run_name not found: {run_dir}")
        elif final_candidates:
            model_path = final_candidates[-1].resolve()
            inferred_vec = (model_path.parent / "vecnormalize.pkl").resolve() if (model_path.parent / "vecnormalize.pkl").exists() else None
        else:
            raise FileNotFoundError(
                f"Could not auto-resolve latest SAC-Lag model under {output_root}."
            )

    if cfg.vecnormalize_path:
        vec_path = Path(cfg.vecnormalize_path).resolve()
    elif inferred_vec is not None:
        vec_path = inferred_vec
    else:
        vec_path = None
    return model_path, vec_path


def main(cfg: SaferlLibSACLagEvalConfig) -> None:
    ensure_repo_paths()
    import_upstream_components()
    model_path, vec_path = _resolve_model_path(cfg)
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    eval_dir = create_output_dir(cfg.output_root, name=cfg.eval_name or f"eval_{model_path.stem}")
    save_json(config_to_dict(cfg), eval_dir / "eval_config.json")

    vecnormalize_template = None
    if vec_path is not None:
        vecnormalize_template = load_vecnormalize_template(cfg, seed=int(cfg.seeds[0]), vecnormalize_path=vec_path)

    model_env = make_vec_env(
        cfg,
        seed=int(cfg.seeds[0]),
        monitor_path=eval_dir / "load_env_monitor" / "load_env",
        training=False,
        vecnormalize_template=vecnormalize_template,
    )
    try:
        model = load_model(model_path, env=model_env, device=cfg.device)
        results = evaluate_model(
            model,
            cfg,
            seeds=cfg.seeds,
            episodes_per_seed=int(cfg.episodes_per_seed),
            deterministic=bool(cfg.deterministic),
            output_dir=eval_dir / "results",
            mode="eval",
            vecnormalize_template=vecnormalize_template,
        )
    finally:
        model_env.close()
        if vecnormalize_template is not None:
            vecnormalize_template.close()

    save_json(
        {
            "model_path": str(model_path),
            "vecnormalize_path": str(vec_path) if vec_path is not None else None,
            "aggregate": results["aggregate"],
        },
        eval_dir / "eval_result.json",
    )
    print(f"Evaluation complete. eval_dir={eval_dir}")


if __name__ == "__main__":
    main(tyro.cli(SaferlLibSACLagEvalConfig))
