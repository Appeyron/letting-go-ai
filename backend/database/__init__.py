import sqlite3
from pathlib import Path


# ---------------------------------------------------------
# Database configuration
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATABASE_PATH = BASE_DIR / "data" / "letting_go.db"


# ---------------------------------------------------------
# Database connection
# ---------------------------------------------------------

def get_connection():
    """
    Create and return a SQLite database connection.
    """

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    connection.row_factory = sqlite3.Row

    return connection