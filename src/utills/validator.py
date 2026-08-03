from src.models.params import SearchParameters
from src.models.entities import CategoryEnum, DistrictEnum, ProvinceEnum, DifficultyLevelEnum


def _match_enum(enum_class, value):
    if value is None:
        return None

    if isinstance(value, enum_class):
        return value

    normalized_value = str(value).strip().lower()
    for member in enum_class:
        if member.value.lower() == normalized_value or member.name.lower() == normalized_value:
            return member
    return None


def _map_category(value):
    if value is None:
        return None

    if isinstance(value, CategoryEnum):
        return value

    normalized_value = str(value).strip().lower()
    aliases = {
        "waterfall": CategoryEnum.WATERFALL,
        "waterfalls": CategoryEnum.WATERFALL,
        "falls": CategoryEnum.WATERFALL,
        "beach": CategoryEnum.BEACH,
        "beaches": CategoryEnum.BEACH,
        "coast": CategoryEnum.BEACH,
        "coastal": CategoryEnum.BEACH,
        "historical": CategoryEnum.HISTORICAL_SITE,
        "historical_site": CategoryEnum.HISTORICAL_SITE,
        "temple": CategoryEnum.HISTORICAL_SITE,
        "heritage": CategoryEnum.HISTORICAL_SITE,
        "ruins": CategoryEnum.HISTORICAL_SITE,
        "mountain": CategoryEnum.MOUNTAIN,
        "mountains": CategoryEnum.MOUNTAIN,
        "hike": CategoryEnum.MOUNTAIN,
        "trek": CategoryEnum.MOUNTAIN,
        "national_park": CategoryEnum.NATIONAL_PARK,
        "national park": CategoryEnum.NATIONAL_PARK,
        "park": CategoryEnum.NATIONAL_PARK,
        "safari": CategoryEnum.NATIONAL_PARK,
        "wildlife": CategoryEnum.NATIONAL_PARK,
        "forest": CategoryEnum.NATIONAL_PARK,
    }

    return aliases.get(normalized_value)


def validate_search_parameters(
    params: SearchParameters
) -> SearchParameters:
    """
    Validates extracted LLM parameters
    against database-supported values.
    """

    params.category = _map_category(params.category)
    params.district = _match_enum(DistrictEnum, params.district)
    params.province = _match_enum(ProvinceEnum, params.province)
    params.trekking_difficulty = _match_enum(DifficultyLevelEnum, params.trekking_difficulty)

    return params