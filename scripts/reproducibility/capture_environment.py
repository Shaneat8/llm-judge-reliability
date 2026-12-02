"""Capture local software and Ollama model details for experiment reproducibility.

Run from the repository root:
    python scripts/reproducibility/capture_environment.py
"""

import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "results" / "logs" / "environment_manifest.json"

DISTRIBUTIONS = [
    "datasets",
    "pandas",
    "torch",
    "transformers",
    "huggingface-hub",
    "streamlit",
    "scikit-learn",
    "tqdm",
    "matplotlib",
    "seaborn",
    "pytest",
]


def command_output(command):
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        return {
            "command": command,
            "return_code": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return {"command": command, "error": str(error)}


def main():
    packages = {}
    for name in DISTRIBUTIONS:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    manifest = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "ollama_version": command_output(["ollama", "--version"]),
        "ollama_models": command_output(["ollama", "list"]),
        "judge_model_details": command_output(["ollama", "show", "qwen3:8b"]),
    }

    output = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Environment manifest saved to: {output}")


if __name__ == "__main__":
    main()
