# Sourced by start_picker.sh and tuck_arm.sh. Sets PY to the python of the conda environment the demo runs in
# (CONDA_ENV, default sam3), looking where conda says it lives, then in ~/anaconda3, ~/miniconda3 and
# ~/miniforge3. A PY set beforehand is kept. PY stays empty if the environment isn't found.
if [ -z "${PY:-}" ]; then
  CONDA_ENV=${CONDA_ENV:-sam3}
  conda_root=
  if [ -n "${CONDA_EXE:-}" ]; then      # .../anaconda3/Scripts/conda.exe (Windows) or .../anaconda3/bin/conda
    conda_root=$(dirname "$(dirname "${CONDA_EXE//\\//}")")     # (Git Bash takes C:/... paths too)
  fi
  for root in "$conda_root" "$HOME/anaconda3" "$HOME/miniconda3" "$HOME/miniforge3"; do
    [ -n "$root" ] || continue
    for exe in "$root/envs/$CONDA_ENV/python.exe" "$root/envs/$CONDA_ENV/bin/python"; do
      if [ -x "$exe" ]; then PY=$exe; break 2; fi
    done
  done
fi
