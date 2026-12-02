from pathlib import Path

### ~~~ PROJECT ROOT ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PROJECT_ROOT = Path(__file__).resolve().parents[2]

### ~~~ DATA DIR ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

DATA_DIR        = PROJECT_ROOT / "data"
SUPPLEMENT_DIR  = DATA_DIR / "supplement"
CLIMATOLOGY_DIR = DATA_DIR / "climatology"