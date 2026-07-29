import os
from typing import Any, Dict, List, Optional, Tuple, Union

import psycopg2
from psycopg2 import extensions
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

class PostgreManager:
    """A PostgreSQL client that manages database connections and entity persistence."""

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        database: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        connect_timeout: int = 5,
    ):
        self.host = host or os.getenv("DB_HOST", "localhost")
        self.port = int(port or os.getenv("DB_PORT", 5435))
        self.database = database or os.getenv("DB_NAME")
        self.user = user or os.getenv("DB_USER")
        self.password = password or os.getenv("DB_PASSWORD")
        self.connect_timeout = connect_timeout
        self.connection: Optional[extensions.connection] = None

        self._validate_config()

    def _validate_config(self) -> None:
        if not all([self.database, self.user, self.password]):
            raise ValueError(
                "Missing database configuration. Ensure DB_NAME, DB_USER, and DB_PASSWORD are set."
            )

    def connect(self) -> extensions.connection:
        """Open a database connection if not already connected."""
        if self.connection and self.connection.closed == 0:
            return self.connection

        self.connection = psycopg2.connect(
            host=self.host,
            port=self.port,
            database=self.database,
            user=self.user,
            password=self.password,
            connect_timeout=self.connect_timeout,
        )
        return self.connection

    def close(self) -> None:
        """Close the active database connection."""
        if self.connection and self.connection.closed == 0:
            self.connection.close()
        self.connection = None

    def __enter__(self) -> "PostgreManager":
        self.connect()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def execute_query(
        self, query: str, params: Optional[Tuple[Any, ...]] = None
    ) -> List[Dict[str, Any]]:
        """Execute a read-only SQL query and return the results as dictionaries."""
        connection = self.connect()
        try:
            with connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(query, params)
                return cursor.fetchall()
        except Exception as error:
            print(f"Query Execution Error: {error}")
            return []

    def execute_write(self, query: str, params: Optional[Tuple[Any, ...]] = None) -> bool:
        """Execute a write SQL query and commit the transaction."""
        connection = self.connect()
        try:
            with connection.cursor() as cursor:
                cursor.execute(query, params)
            connection.commit()
            return True
        except Exception as error:
            connection.rollback()
            print(f"Transaction failed, rolled back: {error}")
            return False

    def create_tables(self) -> bool:
        """Create attraction and waterfall tables if they do not already exist."""
        create_attractions_table = """
        CREATE TABLE IF NOT EXISTS attractions (
            id SERIAL PRIMARY KEY,
            name VARCHAR(255) NOT NULL,
            ticket_price NUMERIC(10, 2) DEFAULT 0.00,
            open_from TIME,
            open_to TIME,
            district VARCHAR(255),
            province VARCHAR(255),
            category VARCHAR(50) NOT NULL DEFAULT 'attraction'
        );
        """

        create_waterfalls_table = """
        CREATE TABLE IF NOT EXISTS waterfalls (
            id INT PRIMARY KEY,
            height NUMERIC(6, 2) NOT NULL,
            safe_for_swimming BOOLEAN DEFAULT FALSE,
            trekking_difficulty VARCHAR(50) DEFAULT 'Easy',
            CONSTRAINT fk_attraction
                FOREIGN KEY (id)
                REFERENCES attractions(id)
                ON DELETE CASCADE
        );
        """

        try:
            self.execute_write(create_attractions_table)
            self.execute_write(create_waterfalls_table)
            return True
        except Exception as error:
            print(f"Error creating tables: {error}")
            return False

    def insert_attraction(self, attraction: Attraction) -> Optional[int]:
        """Insert an attraction and return its generated id."""
        attraction_query = """
        INSERT INTO attractions (
            name,
            ticket_price,
            open_from,
            open_to,
            district,
            province,
            category
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        RETURNING id;
        """

        params = (
            attraction.name,
            attraction.ticket_price,
            attraction.open_from,
            attraction.open_to,
            attraction.district,
            attraction.province,
            attraction.category,
        )

        rows = self.execute_query(attraction_query, params)
        if not rows:
            return None

        attraction.id = rows[0]["id"]
        return attraction.id

    def insert_waterfall(self, waterfall: Waterfall) -> Optional[int]:
        """Insert a waterfall and its base attraction record."""
        waterfall.category = "waterfall"
        attraction_id = waterfall.id or self.insert_attraction(waterfall)
        if attraction_id is None:
            return None

        waterfall.id = attraction_id

        waterfall_query = """
        INSERT INTO waterfalls (
            id,
            height,
            safe_for_swimming,
            trekking_difficulty
        ) VALUES (%s, %s, %s, %s)
        ON CONFLICT (id) DO UPDATE SET
            height = EXCLUDED.height,
            safe_for_swimming = EXCLUDED.safe_for_swimming,
            trekking_difficulty = EXCLUDED.trekking_difficulty;
        """

        params = (
            attraction_id,
            waterfall.height,
            waterfall.safe_for_swimming,
            waterfall.trekking_difficulty,
        )

        return attraction_id if self.execute_write(waterfall_query, params) else None

    def save(self, attraction: Attraction) -> Optional[int]:
        """Save an Attraction or Waterfall entity to the database."""
        if isinstance(attraction, Waterfall):
            return self.insert_waterfall(attraction)
        return self.insert_attraction(attraction)

    def fetch_dynamic_sql_metadata(self, hits_by_category: Dict[str, List[int]]) -> Dict[int, Dict[str, Any]]:
        """Dynamically joins the correct child table depending on the category."""
        category_tables = {
            "waterfall": "waterfalls",
            "beach": "beaches",
            "national_park": "national_parks"
        }
        
        hydrated_results = {}
        
        for category, ids in hits_by_category.items():
            if not ids:
                continue
                
            child_table = category_tables.get(category)
            
            # Avoid duplicate 'id' columns in RealDictCursor by explicitly naming parent columns
            if child_table:
                # Security whitelist check before injecting string
                if child_table not in category_tables.values():
                    continue
                
                query = f"""
                SELECT a.id, a.name, a.ticket_price, a.open_from, a.open_to, a.district, a.province, a.category, c.*
                FROM attractions a
                LEFT JOIN {child_table} c ON a.id = c.id
                WHERE a.id IN %s;
                """
            else:
                query = "SELECT * FROM attractions WHERE id IN %s;"
                
            # Leverage internal safely managed execute_query method
            rows = self.execute_query(query, (tuple(ids),))
            for row in rows:
                hydrated_results[row["id"]] = dict(row)
                
        return hydrated_results

def get_default_client() -> PostgreManager:
    """Create a PostgreManager using environment variables."""
    return PostgreManager()

