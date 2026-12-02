#!/usr/bin/env bash
# Create the project virtual environment and install the pinned dependencies.
set -euo pipefail
cd "$(dirname "$0")"

PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install -q --upgrade pip -i "$PIP_INDEX"
.venv/bin/python -m pip install -i "$PIP_INDEX" -r requirements.txt
.venv/bin/python -c "
import PySide6, vtk, pyvista, pyvistaqt, numpy
print('ENV_OK', 'PySide6', PySide6.__version__, '| VTK', vtk.vtkVersion.GetVTKVersion(),
      '| pyvista', pyvista.__version__, '| numpy', numpy.__version__)
"
