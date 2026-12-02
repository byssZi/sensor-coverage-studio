#!/usr/bin/env bash
# System-level setup for Sensor Coverage Studio on WSL Ubuntu 22.04.
# Run with sudo:  sudo bash setup_system.sh
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

PKGS=(
  python3-venv
  libxcb-cursor0 libxcb-xinerama0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1
  libxcb-render-util0 libxkbcommon-x11-0 libxcb-shape0 libxcb-randr0 libxcb-xfixes0 libxcb-sync1
  mesa-utils
)

apt-get update -qq
apt-get install -y -qq --no-install-recommends "${PKGS[@]}"
echo "SYSTEM_SETUP_DONE"
