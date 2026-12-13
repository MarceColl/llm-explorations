from __future__ import annotations

import argparse
from pathlib import Path

from gojepa.model import GoJEPAEngine
from gojepa.selfplay import evaluate_match_batched


def default_checkpoint_for_size(board_size: int) -> Path:
    return Path.home() / ".cache" / "go-jepa" / f"go_jepa_{board_size}x{board_size}_selfplay.safetensors"


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable MuZero-style Latent Self-Play Trainer for Go-JEPA")
    parser.add_argument("--board-size", type=int, default=9, choices=[5, 7, 9])
    parser.add_argument("--gens", type=int, default=60, help="Target total self-play generations")
    parser.add_argument("--games-per-gen", type=int, default=128, help="Self-play games per generation")
    parser.add_argument("--batch-games", type=int, default=128, help="Parallel self-play games per Metal batch")
    parser.add_argument("--sims", type=int, default=56, help="Latent MCTS simulations per self-play/arena move")
    parser.add_argument("--fast-sims", type=int, default=16, help="Fast-move sims if --playout-cap is enabled")
    parser.add_argument("--full-sims", type=int, default=96, help="Deep policy-move sims if --playout-cap is enabled")
    parser.add_argument("--full-prob", type=float, default=0.35, help="Fraction of full-sims moves if --playout-cap")
    parser.add_argument("--playout-cap", action="store_true", help="Enable KataGo Playout Cap Randomization")
    parser.add_argument("--steps", type=int, default=200, help="Compiled AMP gradient steps per generation (batch=128)")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size")
    parser.add_argument("--bootstrap-games", type=int, default=500, help="Initial Gen 0 tactical bootstrap games")
    parser.add_argument("--bootstrap-steps", type=int, default=900, help="Initial Gen 0 compiled AMP steps (batch=128)")
    parser.add_argument("--arena-every", type=int, default=5, help="Run 16-game arena vs Gen 0 every N gens")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--retrain", action="store_true", help="Delete existing checkpoint and start from Gen 0")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint) if args.checkpoint else default_checkpoint_for_size(args.board_size)
    if args.retrain:
        for p in (
            ckpt,
            ckpt.with_suffix(".json"),
            ckpt.with_name(ckpt.stem + "_gen0.safetensors"),
            ckpt.with_name(ckpt.stem + "_buffer.npz"),
        ):
            if p.exists():
                p.unlink()

    if ckpt.exists():
        print(f"Resuming {args.board_size}x{args.board_size} Go-JEPA from {ckpt}...", flush=True)
    else:
        print(
            f"Bootstrapping {args.board_size}x{args.board_size} Gen 0 "
            f"({args.bootstrap_games} games, {args.bootstrap_steps} steps)...",
            flush=True,
        )

    eng = GoJEPAEngine(
        board_size=args.board_size,
        n_games=args.bootstrap_games,
        steps=args.bootstrap_steps,
        checkpoint_path=ckpt,
    )
    if ckpt.exists() and not eng._buf_b:
        eng.load_checkpoint(ckpt, load_buffer=True)
    assert eng.probe is not None
    print(
        f"Ready at Gen {eng.generation} (Champion G{eng.champion_gen}, buf={sum(len(x) for x in eng._buf_b)} win) | "
        f"{eng.param_count:,} params | latent={args.board_size}x{args.board_size}x{eng.model.latent_c} | "
        f"probe s0={eng.probe.val_acc:.4f}, s1={eng.probe.imagined_acc:.4f}",
        flush=True,
    )

    while eng.generation < args.gens:
        next_gen = eng.generation + 1
        prog = next_gen / max(args.gens, 1)
        lr = 4.0e-4 if prog <= 0.35 else (2.5e-4 if prog <= 0.70 else 1.5e-4)
        # If previous gen triggered a rollback, dampen LR by 0.6x for one step
        if eng.selfplay_history and eng.selfplay_history[-1].get("gate_status") == "ROLLBACK":
            lr *= 0.6
        do_gen0 = (next_gen % args.arena_every == 0) or (next_gen == args.gens)

        rec = eng.run_selfplay_generation(
            n_games=args.games_per_gen,
            batch_size_games=args.batch_games,
            n_sims=args.sims,
            fast_sims=args.fast_sims,
            full_sims=args.full_sims,
            full_search_prob=args.full_prob,
            playout_cap_rand=args.playout_cap,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=lr,
            max_buffer_gens=6,
            eval_games=16,
            league_frac=0.25,
            promote_threshold=0.55,
            rollback_threshold=0.375,
            run_gen0_arena=do_gen0,
        )
        g0_str = (
            f" | vs Gen0: {rec['vs_gen0_wins']}/{rec['vs_gen0_games']} ({rec['vs_gen0_win_rate']*100:.0f}%)"
            if rec["vs_gen0_wins"] is not None
            else ""
        )
        print(
            f"Gen {rec['gen']:3d}/{args.gens} [{rec['gate_status']:8s} champ=G{rec['champion_gen']:2d}]: "
            f"sp={rec['selfplay_games']}g({rec['league_games']}lg)/{rec['selfplay_s']}s "
            f"({rec['games_per_s']} g/s, avg {rec['avg_moves']}m, B={rec['black_win_rate']*100:.0f}%) "
            f"| tr={rec['train_s']}s (dyn={rec['dyn_loss']}, val={rec['val_loss']}, own={rec['own_loss']}) "
            f"| probe={rec['probe_val_acc']:.3f}/{rec['probe_imagined_acc']:.3f} "
            f"| vs G{rec['prev_champion_gen']}: {rec['vs_champ_wins']}/{rec['vs_champ_games']} ({rec['vs_champ_win_rate']*100:.0f}%){g0_str}",
            flush=True,
        )

    if eng._gen0_model is not None and eng._champion_model is not None and eng.generation > 0:
        final_arena = evaluate_match_batched(
            eng._champion_model,
            eng._gen0_model,
            board_size=args.board_size,
            n_games=24,
            n_sims=max(args.sims, 80),
            seed=2026,
        )
        print(
            f"\nFINAL 24-GAME ARENA ({args.board_size}x{args.board_size} Champion Gen {eng.champion_gen} vs Gen 0): "
            f"{final_arena['wins']}/{final_arena['games']} ({final_arena['win_rate']*100:.1f}%) "
            f"[B: {final_arena['wins_as_black']}/12, W: {final_arena['wins_as_white']}/12]",
            flush=True,
        )
    print(f"Checkpoint saved to {ckpt}", flush=True)


if __name__ == "__main__":
    main()
