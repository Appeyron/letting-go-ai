import sqlite3


# ---------------------------------------------------------
# Database configuration
# ---------------------------------------------------------

DATABASE_PATH = "letting_go.db"


# ---------------------------------------------------------
# Initialize database
# ---------------------------------------------------------

def init_db():
    """
    Create all database tables required by the MVP.
    """

    connection = sqlite3.connect(DATABASE_PATH)
    cursor = connection.cursor()

    # -----------------------------------------------------
    # Users
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            age INTEGER,
            gender TEXT,
            country TEXT,
            occupation TEXT,
            employment_status TEXT,
            education TEXT,
            relationship_status TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # -----------------------------------------------------
    # Life areas
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS life_areas (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            description TEXT
        )
    """)

    # -----------------------------------------------------
    # Messages
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            life_area_id INTEGER,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (user_id)
                REFERENCES users(id),

            FOREIGN KEY (life_area_id)
                REFERENCES life_areas(id)
        )
    """)

    # -----------------------------------------------------
    # Assessments
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            life_area_id INTEGER,
            primary_emotional_state TEXT,
            consciousness_level INTEGER,
            confidence REAL,
            main_evidence TEXT,
            explanation TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (user_id)
                REFERENCES users(id),

            FOREIGN KEY (life_area_id)
                REFERENCES life_areas(id)
        )
    """)

    # -----------------------------------------------------
    # Recommendations
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            assessment_id INTEGER,
            current_state TEXT,
            development_direction TEXT,
            recommendations TEXT,
            reflection_question TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (assessment_id)
                REFERENCES assessments(id)
        )
    """)

    # -----------------------------------------------------
    # Knowledge chunks for RAG
    # -----------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS knowledge_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            title TEXT,
            content TEXT NOT NULL,
            embedding TEXT NOT NULL,
            life_area TEXT,
            emotional_state TEXT,
            consciousness_level INTEGER,
            target_state TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # -----------------------------------------------------
    # Initial life area
    # -----------------------------------------------------

    cursor.execute("""
        INSERT OR IGNORE INTO life_areas (
            name,
            description
        )
        VALUES (?, ?)
    """, (
        "Work",
        "Career and professional life"
    ))

    # -----------------------------------------------------
    # Commit changes
    # -----------------------------------------------------

    connection.commit()
    connection.close()

    print("Database initialized successfully.")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

if __name__ == "__main__":
    init_db()