from sqlalchemy import Column, Integer, String, Numeric, Boolean, Float, ForeignKey
from sqlalchemy.orm import declarative_base

Base = declarative_base()

# --- Parent Base Class ---
class Attraction(Base):
    __tablename__ = 'attractions'

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    ticket_price = Column(Numeric(10, 2), default=0.00)
    open_from = Column(String(50))  # e.g., "08:00:00"
    open_to = Column(String(50))    # e.g., "17:00:00"
    district = Column(String(255))
    province = Column(String(255))
    latitude = Column(Float)
    longitude = Column(Float)
    
    # This column acts as the discriminator for child classes
    category = Column(String(50), nullable=False)

    __mapper_args__ = {
        'polymorphic_on': category,
        'polymorphic_identity': 'attraction'
    }

# --- Child Class 1: Waterfall ---
class Waterfall(Attraction):
    __tablename__ = 'waterfalls'

    # The ID must be a foreign key pointing to the parent table
    id = Column(Integer, ForeignKey('attractions.id', ondelete="CASCADE"), primary_key=True)
    height = Column(Float, default=0.0)
    safe_for_swimming = Column(Boolean, default=False)
    trekking_difficulty = Column(String(50), default="Easy")

    __mapper_args__ = {
        'polymorphic_identity': 'waterfall'
    }