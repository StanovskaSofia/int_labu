from pathlib import Path

def read_secret(name: str) -> str:
    path = Path(f"/run/secrets/{name}")
    try:
        return path.read_text().strip()
    except (FileNotFoundError, IsADirectoryError):
        raise RuntimeError(f"Required secret '{name}' not found at {path}")