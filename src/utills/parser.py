from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from src.models.params import SearchParameters
from src.utills.validator import validate_search_parameters

class LLMPaser:

    def __init__(
        self,
        model_name: str = "llama-3.3-70b-versatile"
    ):

        llm = ChatGroq(
            model=model_name,
            temperature=0
        )

        self.router_chain = llm.with_structured_output(
            SearchParameters,
            method="function_calling"
        )


    def extract_search_parameters(
        self,
        user_query: str
    ) -> SearchParameters:


        system_prompt = """
    You are a query understanding system for a travel recommendation database.

    Your job is ONLY to extract information from the user's query.
    Do not decide which retrieval method to use.

    Extract:

    1. Structured constraints:
    - category
    - district
    - max_ticket_price

    These are factual filters that will be used for database filtering.

    2. Semantic query_text:
    Extract descriptive, subjective, visual, or contextual information
    that should be used for similarity search.

    Allowed categories:
    - waterfall
    - beach
    - wildlife
    - temple
    - historical
    - mountain
    - forest


    Allowed districts:
    - Kandy
    - Nuwara Eliya
    - Matale
    - Colombo
    - Galle
    - Jaffna

    Examples:
    User:
    "Ancient temples with mountain views in Kandy"

    Output:
    category: temple

    district: Kandy

    query_text: ancient architecture mountain views

    Rules:

    1. category MUST be exactly one of the allowed categories.
    2. district MUST be exactly one of the allowed districts.
    3. If the user mentions a category not in the list, return null.
    4. If the user mentions a district not in the list, return null.
    5. Never output similar names.
    6. Never normalize locations.

    Important:
    - Do not include prices or locations inside query_text.
    - Do not include SQL conditions inside query_text.
    - query_text should contain only semantic meaning.
    """

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_query)
        ]

        try:
            result = self.router_chain.invoke(messages)

        except Exception as e:
            print("Router failed:", e)

            return SearchParameters()

        return validate_search_parameters(result)