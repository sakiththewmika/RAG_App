import os
from typing import Any, Dict, List, Optional
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, scoped_session
from dotenv import load_dotenv

from src.models.entities import Base, Attraction, Waterfall, HistoricalSite, NationalPark, Beach, Mountain

# Load environment variables from .env
load_dotenv()

class PostgreManager:
    """A PostgreSQL client that manages database connections and entity persistence via SQLAlchemy."""

    def __init__(self):
        user = os.getenv("DB_USER")
        password = os.getenv("DB_PASSWORD")
        host = os.getenv("DB_HOST", "localhost")
        port = os.getenv("DB_PORT", 5435)
        db_name = os.getenv("DB_NAME")

        if not all([db_name, user, password]):
            raise ValueError("Missing database configuration. Ensure DB_NAME, DB_USER, and DB_PASSWORD are set.")

        db_url = f"postgresql://{user}:{password}@{host}:{port}/{db_name}"
        
        self.engine = create_engine(db_url, echo=False)
        self.Session = scoped_session(sessionmaker(bind=self.engine))

    def create_tables(self) -> None:
        """Create all tables defined in your SQLAlchemy models."""
        try:
            Base.metadata.create_all(self.engine)
            print("Tables created successfully.")
        except Exception as error:
            print(f"Error creating tables: {error}")

    def save(self, entity: Attraction) -> Optional[int]:
        """Save an Attraction or any child entity (like Waterfall) to the database."""
        session = self.Session()
        try:
            session.add(entity)
            session.commit()
            session.refresh(entity) # Populate the auto-generated ID
            return entity.id
        except Exception as error:
            session.rollback()
            print(f"Failed to save entity: {error}")
            return None
        finally:
            session.close()

    def fetch_dynamic_sql_metadata(self, hits_by_category: Dict[str, List[int]]) -> Dict[int, Dict[str, Any]]:
        """Dynamically fetches entities. SQLAlchemy handles joining child tables automatically."""
        # Flatten all IDs requested across all categories
        all_ids = []
        for ids in hits_by_category.values():
            all_ids.extend(ids)
            
        if not all_ids:
            return {}

        session = self.Session()
        try:
            # Query the base Attraction class. SQLAlchemy joins waterfalls/beaches automatically based on ID.
            results = session.query(Attraction).filter(Attraction.id.in_(all_ids)).all()
            
            hydrated_results = {}
            for row in results:
                # Convert the ORM object to a dictionary, dropping SQLAlchemy's internal state tracking variable
                row_dict = {k: v for k, v in row.__dict__.items() if not k.startswith('_')}
                hydrated_results[row.id] = row_dict
                
            return hydrated_results
        finally:
            session.close()

    def structured_search(self, category: Any, conditions: str, params: dict) -> List[Dict[str, Any]]:
        """
        Retrieves factual information. 
        Note: conditions should use named parameters (e.g., 'height > :h') and params should be a dict.
        """
        # 1. Safely normalize the category to lowercase string 
        # (Handles 'WATERFALL', 'waterfall', or even CategoryEnum.WATERFALL)
        category_str = str(category).lower()
        if '.' in category_str: # In case the enum itself is passed (e.g., 'CategoryEnum.WATERFALL')
            category_str = category_str.split('.')[-1]
            
        # 2. Map normalized category strings to their ORM classes
        category_models = {
            "waterfall": Waterfall,
            "mountain": Mountain,           
            "national_park": NationalPark,
            "historical_site": HistoricalSite, 
            "beach": Beach,
            "attraction": Attraction
        }
        
        model_class = category_models.get(category_str, Attraction)
        session = self.Session()
        
        try:
            query = session.query(model_class).filter(text(conditions)).params(**params)
            results = query.all()
            
            output = []
            for row in results:
                row_dict = {k: v for k, v in row.__dict__.items() if not k.startswith('_')}
                output.append(row_dict)
                
            return output
        except Exception as error:
            print(f"Structured search error: {error}")
            return []
        finally:
            session.close()

def get_default_client() -> PostgreManager:
    """Create a PostgreManager using environment variables."""
    return PostgreManager()