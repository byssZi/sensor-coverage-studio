#!/usr/bin/env bash
# Launch Sensor Coverage Studio (desktop GUI). Extra arguments are passed to `python -m app`, see README.md.
set -euo pipefail
cd "$(dirname "$0")"

export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"   # VTK needs the X11 (XWayland) path of WSLg
export PYTHONUNBUFFERED=1
mkdir -p logs

if [ ! -x .venv/bin/python ]; then
  echo "虚拟环境不存在，请先运行:  sudo bash setup_system.sh && bash setup_env.sh" >&2
  exit 1
fi

# Output is shown in the terminal and appended to logs/ (the Windows launcher starts without a console).
# The harmless "Dropped Escape call" notice of the WSLg graphics driver is filtered out.
exec .venv/bin/python -m app "$@" \
  > >(tee -a logs/stdout.log) \
  2> >(grep --line-buffered -v "ulEscapeCode" | tee -a logs/stderr.log >&2)
