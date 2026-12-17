"""Build a portable source archive. Use an explicit allowlist to exclude data and credentials."""
import tarfile
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    archive = here / "s4000.tar.gz"
    files = [
        "__init__.py", "space.py", "network.py", "optimizer.py", "proposals.py",
        "check.py", "data.py", "supernet.py", "runtime.py", "train.py", "search.py",
        "evaluate.py", "test_twostage.py", "s4000.sh", "requirements.txt", "README.md", "package.py",
    ]
    with tarfile.open(archive, "w:gz") as tar:
        for name in files:
            tar.add(here / name, arcname=Path("llmpso-darts") / here.name / name)
    print(archive)


if __name__ == "__main__":
    main()
