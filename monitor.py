"""Live training progress monitor.

Reads training_state.json written by train_stage1.py and displays a dashboard.

Usage:
    python monitor.py                                # auto-detect from config
    python monitor.py --state runs/training_state.json
    python monitor.py --watch                        # auto-refresh every 5s
"""

import argparse
import json
import os
import sys
import time


def load_state(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def render_bar(value, max_val, width=30, fill="█", empty="░"):
    ratio = min(value / max_val, 1.0) if max_val > 0 else 0
    filled = int(width * ratio)
    return fill * filled + empty * (width - filled)


def display(state):
    if state is None:
        print("  Waiting for training to start...")
        return

    os.system("clear" if os.name != "nt" else "cls")

    status = state.get("status", "unknown")
    epoch = state.get("epoch", 0)
    total_epochs = state.get("total_epochs", 1)
    step = state.get("global_step", 0)
    iters_per_epoch = state.get("total_iters_per_epoch", 1)
    total_iters = total_epochs * iters_per_epoch
    eta = state.get("eta", "?")
    best_psnr = state.get("best_val_psnr", 0)
    cb_size = state.get("codebook_size", 512)
    losses = state.get("current_losses", {})
    cb = state.get("codebook_metrics", {})
    warnings = state.get("warnings", [])

    epoch_progress = epoch / total_epochs if total_epochs > 0 else 0
    iter_progress = step / total_iters if total_iters > 0 else 0

    print()
    print(f"  ╔══════════════════════════════════════════════════════════════════╗")
    print(f"  ║           LAR-SR Video SR  -  Stage 1 Training Monitor          ║")
    print(f"  ╚══════════════════════════════════════════════════════════════════╝")
    print()

    # Status
    status_icon = {"training": "RUNNING", "completed": "DONE", "initializing": "INIT"}.get(status, status)
    print(f"  Status: {status_icon}    ETA: {eta}    Best PSNR: {best_psnr:.2f} dB")
    print()

    # Progress bars
    print(f"  Epoch  [{render_bar(epoch, total_epochs)}] {epoch}/{total_epochs}")
    print(f"  Iter   [{render_bar(step, total_iters)}] {step:,}/{total_iters:,}")
    print()

    # Losses
    print(f"  ┌─── Losses ────────────────────────────────────────────────────┐")
    print(f"  │  total  = {losses.get('total',0):>8.4f}    recon  = {losses.get('recon',0):>8.4f}        │")
    print(f"  │  coarse = {losses.get('coarse',0):>8.4f}    commit = {losses.get('commit',0):>8.4f}        │")
    print(f"  │  entropy= {losses.get('entropy',0):>8.4f}                                     │")
    print(f"  └───────────────────────────────────────────────────────────────┘")
    print()

    # Codebook health
    util = cb.get("utilization", 0)
    pplx = cb.get("perplexity", 0)
    dead = cb.get("dead_codes", 0)
    top10 = cb.get("top10_dominance", 0)
    ent = cb.get("entropy", 0)

    # Color-coded indicators (via text)
    util_status = "OK" if util > 0.9 else ("WARN" if util > 0.5 else "BAD")
    dead_status = "OK" if dead < cb_size * 0.05 else ("WARN" if dead < cb_size * 0.2 else "BAD")
    top10_status = "OK" if top10 < 0.05 else ("WARN" if top10 < 0.2 else "BAD")

    print(f"  ┌─── Codebook Health (K={cb_size}) ────────────────────────────────┐")
    print(f"  │  Utilization  [{render_bar(util, 1.0, 20)}] {util:>6.1%}  {util_status:>4s}  │")
    print(f"  │  Perplexity   [{render_bar(pplx, cb_size, 20)}] {pplx:>5.0f}/{cb_size}  │")
    print(f"  │  Dead codes   {dead:>4.0f}/{cb_size}                            {dead_status:>4s}  │")
    print(f"  │  Top-10 share [{render_bar(top10, 0.5, 20)}] {top10:>6.1%}  {top10_status:>4s}  │")
    print(f"  │  Entropy      {ent:>6.3f} / {__import__('math').log(cb_size):.3f} (max)               │")
    print(f"  └───────────────────────────────────────────────────────────────┘")

    # Warnings
    if warnings:
        print()
        print(f"  ┌─── Warnings ──────────────────────────────────────────────────┐")
        for w in warnings:
            print(f"  │  {w:<63s} │")
        print(f"  └───────────────────────────────────────────────────────────────┘")

    # Recent epoch history (last 5)
    history = state.get("epoch_history", [])
    if history:
        recent = history[-5:]
        print()
        print(f"  ┌─── Recent Epochs ─────────────────────────────────────────────┐")
        print(f"  │  {'Ep':>3s}  {'Time':>6s}  {'Total':>7s}  {'Recon':>7s}  "
              f"{'Coarse':>7s}  {'Util':>5s}  {'Pplx':>5s}  {'ValPSNR':>7s} │")
        print(f"  │  {'─'*3}  {'─'*6}  {'─'*7}  {'─'*7}  "
              f"{'─'*7}  {'─'*5}  {'─'*5}  {'─'*7} │")
        for h in recent:
            e = h["epoch"]
            t = h["time"]
            lo = h["losses"]
            c = h.get("codebook", {})
            v = h.get("val")
            vpsnr = f"{v['val/psnr']:.2f}" if v and "val/psnr" in v else "  -  "
            print(
                f"  │  {e:>3d}  {t:>5.0f}s  {lo['total']:>7.4f}  {lo['recon']:>7.4f}  "
                f"{lo['coarse']:>7.4f}  {c.get('utilization',0):>4.0%}  "
                f"{c.get('perplexity',0):>5.0f}  {vpsnr:>7s} │"
            )
        print(f"  └───────────────────────────────────────────────────────────────┘")

    print()
    print(f"  Last updated: {state.get('start_time', '?')}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", default=None, help="Path to training_state.json")
    parser.add_argument("--log_dir", default="runs", help="Log directory")
    parser.add_argument("--watch", action="store_true", help="Auto-refresh every 5s")
    args = parser.parse_args()

    if args.state:
        state_path = args.state
    else:
        state_path = os.path.join(args.log_dir, "training_state.json")

    if args.watch:
        try:
            while True:
                state = load_state(state_path)
                display(state)
                if state and state.get("status") == "completed":
                    print("  Training completed.")
                    break
                time.sleep(5)
        except KeyboardInterrupt:
            print("\n  Monitor stopped.")
    else:
        state = load_state(state_path)
        if state is None:
            print(f"No training state found at {state_path}")
            print(f"Start training first or specify --state path")
            sys.exit(1)
        display(state)


if __name__ == "__main__":
    main()
