import os
import psycopg2 
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

def get_db_connection():
    """
    Establishes and returns a connection to the PostgreSQL database.
    """
    # 1. Fetch values and ensure port is an integer
    db_host = os.getenv("DB_HOST", "localhost")
    db_port = int(os.getenv("DB_PORT", 5435))
    db_name = os.getenv("DB_NAME")
    db_user = os.getenv("DB_USER")
    db_password = os.getenv("DB_PASSWORD")

    # Quick check to ensure variables aren't empty
    if not all([db_name, db_user, db_password]):
        raise ValueError("Missing database configuration! Check your .env file.")

    try:
        connection = psycopg2.connect(
            host=db_host,
            port=db_port,
            database=db_name,
            user=db_user,
            password=db_password,
            connect_timeout=5  # Times out after 5 seconds instead of hanging
        )
        return connection
    except Exception as error:
        print(f"Connection error details: {error}")
        raise error

def execute_query(query: str, params: tuple = None) -> list[dict]:
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(query, params)
            results = cursor.fetchall()
            return results
    except Exception as error:
        print(f"Query Execution Error: {error}")
        return []
    finally:
        conn.close()

def execute_write(query: str, params: tuple = None) -> bool:
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(query, params)
            conn.commit()
            return True
    except Exception as error:
        conn.rollback()
        print(f"Transaction failed, rolled back: {error}")
        return False
    finally:
        conn.close()


def create_tables() -> bool:
    """
    Creates the attractions and waterfalls tables using the shared query helpers.
    """
    check_tables_query = """
    SELECT EXISTS (
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = 'public'
          AND table_name IN ('attractions', 'waterfalls')
    ) AS tables_exist;
    """

    create_attractions_table = """
    CREATE TABLE IF NOT EXISTS attractions (
        id SERIAL PRIMARY KEY,
        name VARCHAR(255) NOT NULL,
        ticket_price NUMERIC(10, 2) DEFAULT 0.00,
        open_from TIME,
        open_to TIME
    );
    """

    create_waterfalls_table = """
    CREATE TABLE IF NOT EXISTS waterfalls (
        id INT PRIMARY KEY,
        height NUMERIC(6, 2) NOT NULL,
        CONSTRAINT fk_attraction
            FOREIGN KEY (id)
            REFERENCES attractions(id)
            ON DELETE CASCADE
    );
    """

    print("Connecting to database to create tables...")

    try:
        # existing_tables = execute_query(check_tables_query)
        # if existing_tables and existing_tables[0].get("tables_exist"):
        #     print("'attractions' and 'waterfalls' tables already exist.")
        #     return True
        execute_write(create_attractions_table)
        execute_write(create_waterfalls_table)
        print("Successfully created 'attractions' and 'waterfalls' tables!")
        return True
    except Exception as error:
        print(f"Error creating tables: {error}")
        return False

