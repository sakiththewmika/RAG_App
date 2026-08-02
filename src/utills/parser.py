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
Extract search filters from the user query.

Return only these fields: category, district, province, max_ticket_price, trekking_difficulty, safe_for_swimming, unesco_world_heritage, query_text.

Use exact enum values when possible:
category: waterfall, national_park, historical_site, mountain, beach
district and province: use the database names exactly
trekking_difficulty: Easy, Moderate, Hard, Expert

Map obvious user words to the closest enum, for example:
temple/heritage/ruins -> historical_site
park/safari/wildlife/forest -> national_park
falls/waterfall -> waterfall
hike/trek/mountain -> mountain
beach/coast -> beach

Put only descriptive intent in query_text. If unsure, return null.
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