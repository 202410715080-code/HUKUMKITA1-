import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

ROOT_DIR = Path(__file__).resolve().parents[1]
DATABASE_PATH = ROOT_DIR / "data" / "hukumkita.db"
LEGACY_DATABASE_PATH = ROOT_DIR / "data" / "hukumkita_auth.db"


@contextmanager
def database() -> Generator[sqlite3.Connection, None, None]:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database() -> None:
    with database() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS search_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                query TEXT NOT NULL,
                filter_uu TEXT,
                snapshot_json TEXT NOT NULL,
                best_distance REAL,
                article_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS bookmarks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                kind TEXT NOT NULL CHECK (kind IN ('case', 'article')),
                title TEXT NOT NULL,
                data_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS sessions_user_id_idx ON sessions(user_id);
            CREATE INDEX IF NOT EXISTS search_history_user_time_idx
                ON search_history(user_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS bookmarks_user_time_idx
                ON bookmarks(user_id, created_at DESC);
            """
        )
    migrate_legacy_auth_data()


def migrate_legacy_auth_data() -> None:
    if not LEGACY_DATABASE_PATH.is_file() or LEGACY_DATABASE_PATH == DATABASE_PATH:
        return

    legacy = sqlite3.connect(LEGACY_DATABASE_PATH, timeout=10)
    legacy.row_factory = sqlite3.Row
    try:
        tables = {
            row["name"]
            for row in legacy.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if "users" not in tables:
            return
        legacy_users = legacy.execute(
            """
            SELECT id, username, email, password_hash, role, created_at
            FROM users ORDER BY id
            """
        ).fetchall()
        legacy_sessions = (
            legacy.execute(
                "SELECT token_hash, user_id, expires_at FROM sessions"
            ).fetchall()
            if "sessions" in tables
            else []
        )
    finally:
        legacy.close()

    user_id_map = {}
    with database() as connection:
        for old_user in legacy_users:
            matches = connection.execute(
                "SELECT id, username, email FROM users WHERE username = ? OR email = ?",
                (old_user["username"], old_user["email"]),
            ).fetchall()
            if matches:
                if (
                    len(matches) != 1
                    or matches[0]["username"].casefold() != old_user["username"].casefold()
                    or matches[0]["email"].casefold() != old_user["email"].casefold()
                ):
                    raise RuntimeError(
                        "Akun pada database lama berbenturan dengan akun berbeda di data/hukumkita.db."
                    )
                user_id_map[old_user["id"]] = matches[0]["id"]
                continue

            cursor = connection.execute(
                """
                INSERT INTO users (username, email, password_hash, role, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    old_user["username"],
                    old_user["email"],
                    old_user["password_hash"],
                    old_user["role"],
                    old_user["created_at"],
                ),
            )
            user_id_map[old_user["id"]] = cursor.lastrowid

        for old_session in legacy_sessions:
            new_user_id = user_id_map.get(old_session["user_id"])
            if new_user_id is not None:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO sessions (token_hash, user_id, expires_at)
                    VALUES (?, ?, ?)
                    """,
                    (
                        old_session["token_hash"],
                        new_user_id,
                        old_session["expires_at"],
                    ),
                )
