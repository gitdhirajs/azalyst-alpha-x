#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ALPHA_DISCORD_WEBHOOK="$(cat "$HOME/.config/azalyst-alpha-x/discord")"
export ALPHA_PROFILE="$(cat "$HOME/.config/azalyst-alpha-x/profile")"
export ALPHA_DISCORD_USER_ID="$(cat "$HOME/.config/azalyst-alpha-x/mention")"
export ALPHA_SNAPSHOT="$HOME/.config/azalyst-alpha-x/broker.json"
exec .venv/bin/python -u run_scanner.py --send
