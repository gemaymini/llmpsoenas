"""Build a portable source archive. Use an explicit allowlist to exclude data and credentials."""
import tarfile
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    archive = here / "s4000.tar.gz"
    shared = ["__init__.py", "space.py", "network.py", "search.py", "proposals.py"]
    local = ["__init__.py", "check.py", "data.py", "supernet.py", "runtime.py", "train.py",
             "search.py", "evaluate.py", "test_twostage.py", "s4000.sh", "requirements.txt",
             "README.md", "package.py"]
    with tarfile.open(archive, "w:gz") as tar:
        for folder, files in (("darts", shared), (here.name, local)):
            for name in files:
                path = Path(folder) / name
                tar.add(here.parent / path, arcname=Path("llmpso-darts") / path)
    print(archive)


if __name__ == "__main__":
    main()
