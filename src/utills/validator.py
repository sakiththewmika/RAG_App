from src.models.params import SearchParameters


ALLOWED_CATEGORIES = {
    "waterfall",
    "beach",
    "wildlife",
    "temple",
    "historical",
    "mountain",
    "forest"
}


ALLOWED_DISTRICTS = {
    "Kandy",
    "Nuwara Eliya",
    "Matale",
    "Colombo",
    "Galle",
    "Jaffna"
}


def validate_search_parameters(
    params: SearchParameters
) -> SearchParameters:
    """
    Validates extracted LLM parameters
    against database-supported values.
    """

    # Validate category
    if params.category:
        if params.category.lower() not in ALLOWED_CATEGORIES:
            params.category = "Attraction"
        else:
            params.category = params.category.lower()


    # Validate district
    if params.district:
        matched_district = None

        for district in ALLOWED_DISTRICTS:
            if district.lower() == params.district.lower():
                matched_district = district
                break

        params.district = matched_district


    return params