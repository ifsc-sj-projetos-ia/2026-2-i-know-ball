#!/usr/bin/env bash
# Copia as skills do I Know Ball para o Hermes Agent, já com o caminho deste repositório e do uv.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
uv_bin="$(command -v uv)"
for skill in nba-prever nba-titulo; do
  destino="$HOME/.hermes/skills/nba/$skill"
  mkdir -p "$destino"
  sed -e "s|IKNOWBALL_DIR|$repo|g" -e "s|\`UV run|\`$uv_bin run|g" "$repo/hermes/$skill/SKILL.md" > "$destino/SKILL.md"
  echo "instalada: $destino/SKILL.md"
done
