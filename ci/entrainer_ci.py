"""CI training: track, register and export the champion model."""
import subprocess
import sys

for script in ("training/train_mlflow.py", "registry/register_model.py",
               "registry/exporter_modele.py"):
    subprocess.run([sys.executable, script], check=True)
