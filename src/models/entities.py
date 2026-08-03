import enum
from sqlalchemy import Column, Integer, String, Numeric, Boolean, Float, ForeignKey, Enum as SQLEnum
from sqlalchemy.orm import declarative_base

Base = declarative_base()

# ==========================================
# 1. ENUM DEFINITIONS
# ==========================================

class CategoryEnum(str, enum.Enum):
    ATTRACTION = "attraction"
    WATERFALL = "waterfall"
    NATIONAL_PARK = "national_park"
    HISTORICAL_SITE = "historical_site"
    MOUNTAIN = "mountain"
    BEACH = "beach"

class ProvinceEnum(str, enum.Enum):
    CENTRAL = "Central"
    EASTERN = "Eastern"
    NORTH_CENTRAL = "North Central"
    NORTHERN = "Northern"
    NORTH_WESTERN = "North Western"
    SABARAGAMUWA = "Sabaragamuwa"
    SOUTHERN = "Southern"
    UVA = "Uva"
    WESTERN = "Western"

class DistrictEnum(str, enum.Enum):
    AMPARA = "Ampara"
    ANURADHAPURA = "Anuradhapura"
    BADULLA = "Badulla"
    BATTICALOA = "Batticaloa"
    COLOMBO = "Colombo"
    GALLE = "Galle"
    GAMPAHA = "Gampaha"
    HAMBANTOTA = "Hambantota"
    JAFFNA = "Jaffna"
    KALUTARA = "Kalutara"
    KANDY = "Kandy"
    KEGALLE = "Kegalle"
    KILINOCHCHI = "Kilinochchi"
    KURUNEGALA = "Kurunegala"
    MANNAR = "Mannar"
    MATALE = "Matale"
    MATARA = "Matara"
    MONERAGALA = "Moneragala"
    MULLAITIVU = "Mullaitivu"
    NUWARA_ELIYA = "Nuwara Eliya"
    POLONNARUWA = "Polonnaruwa"
    PUTTALAM = "Puttalam"
    RATNAPURA = "Ratnapura"
    TRINCOMALEE = "Trincomalee"
    VAVUNIYA = "Vavuniya"

class DifficultyLevelEnum(str, enum.Enum):
    EASY = "Easy"
    MODERATE = "Moderate"
    HARD = "Hard"
    EXPERT = "Expert"

class ReligiousAffiliationEnum(str, enum.Enum):
    BUDDHISM = "Buddhism"
    HINDUISM = "Hinduism"
    ISLAM = "Islam"
    CHRISTIANITY = "Christianity"
    NONE = "None/Secular"

class HistoricalEraEnum(str, enum.Enum):
    ANURADHAPURA = "Anuradhapura Kingdom"
    POLONNARUWA = "Polonnaruwa Kingdom"
    DAMBADENIYA_GAMPOLA = "Dambadeniya & Gampola Kingdoms"
    KOTTE_JAFFNA = "Kotte & Jaffna Kingdoms"
    KANDY = "Kandy Kingdom"
    COLONIAL = "Colonial Era"
    MODERN = "Modern Era"

class SandTypeEnum(str, enum.Enum):
    GOLDEN = "Golden"
    WHITE = "White"
    BLACK = "Black"
    ROCKY = "Rocky/Pebbled"


# ==========================================
# 2. SQLALCHEMY MODELS
# ==========================================

# --- Parent Base Class ---
class Attraction(Base):
    __tablename__ = 'attractions'

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    ticket_price = Column(Numeric(10, 2), default=0.00)
    open_from = Column(String(50))  # e.g., "08:00:00"
    open_to = Column(String(50))    # e.g., "17:00:00"
    
    # Updated to Enums
    district = Column(SQLEnum(DistrictEnum), nullable=True, index=True)
    province = Column(SQLEnum(ProvinceEnum), nullable=True)
    
    # Polymorphic Discriminator
    category = Column(SQLEnum(CategoryEnum), nullable=False, index=True)

    __mapper_args__ = {
        'polymorphic_on': category,
        'polymorphic_identity': CategoryEnum.ATTRACTION
    }


# --- Child Class 1: Waterfall ---
class Waterfall(Attraction):
    __tablename__ = 'waterfalls'

    id = Column(Integer, ForeignKey('attractions.id', ondelete="CASCADE"), primary_key=True)
    height = Column(Float, default=0.0)
    safe_for_swimming = Column(Boolean, default=False)
    
    # Shared Trekking Difficulty Enum
    trekking_difficulty = Column(SQLEnum(DifficultyLevelEnum), default=DifficultyLevelEnum.EASY)

    __mapper_args__ = {
        'polymorphic_identity': CategoryEnum.WATERFALL
    }


# --- Child Class 2: National Park ---
class NationalPark(Attraction):
    __tablename__ = 'national_parks'

    id = Column(Integer, ForeignKey('attractions.id', ondelete="CASCADE"), primary_key=True)
    area_km2 = Column(Float, default=0.0)
    jeep_safari_required = Column(Boolean, default=True)
    primary_wildlife = Column(String(255))  # Comma-separated or search text (e.g., "Elephants, Leopards")
    camping_allowed = Column(Boolean, default=False)

    __mapper_args__ = {
        'polymorphic_identity': CategoryEnum.NATIONAL_PARK
    }


# --- Child Class 3: Historical Site ---
class HistoricalSite(Attraction):
    __tablename__ = 'historical_sites'

    id = Column(Integer, ForeignKey('attractions.id', ondelete="CASCADE"), primary_key=True)
    built_era = Column(SQLEnum(HistoricalEraEnum), nullable=True)
    unesco_world_heritage = Column(Boolean, default=False)
    religious_affiliation = Column(SQLEnum(ReligiousAffiliationEnum), default=ReligiousAffiliationEnum.NONE)

    __mapper_args__ = {
        'polymorphic_identity': CategoryEnum.HISTORICAL_SITE
    }


# --- Child Class 4: Mountain / Trekking Trail ---
class Mountain(Attraction):
    __tablename__ = 'mountains'

    id = Column(Integer, ForeignKey('attractions.id', ondelete="CASCADE"), primary_key=True)
    elevation_meters = Column(Float, default=0.0)
    
    # Reusing the shared Trekking Difficulty Enum
    trekking_difficulty = Column(SQLEnum(DifficultyLevelEnum), default=DifficultyLevelEnum.MODERATE)
    requires_guide = Column(Boolean, default=False)
    estimated_trek_hours = Column(Float, default=0.0)

    __mapper_args__ = {
        'polymorphic_identity': CategoryEnum.MOUNTAIN
    }


# --- Child Class 5: Beach ---
class Beach(Attraction):
    __tablename__ = 'beaches'

    id = Column(Integer, ForeignKey('attractions.id', ondelete="CASCADE"), primary_key=True)
    ideal_for_surfing = Column(Boolean, default=False)
    has_coral_reefs = Column(Boolean, default=False)
    sand_type = Column(SQLEnum(SandTypeEnum), default=SandTypeEnum.GOLDEN)
    safe_for_swimming = Column(Boolean, default=True)

    __mapper_args__ = {
        'polymorphic_identity': CategoryEnum.BEACH
    }