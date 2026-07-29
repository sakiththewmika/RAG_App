from src.models.retrieval import ScoredChunk, ScoredImage, RetrievedContext
from src.llm.PromptBuilder import PromptBuilder


if __name__ == "__main__":
    waterfall_1 = RetrievedContext(
        attraction_id=101,
        name="Bambarakanda Falls",
        category="Waterfall",
        district="Badulla",
        structured_details={"height_m": 263, "difficulty": "Moderate"},
        text_chunks=[ScoredChunk(text="The tallest waterfall in Sri Lanka.", score=0.95)],
        image_paths=[ScoredImage(image_path="https://example.com/bamba.jpg", score=0.9)]
    )

    waterfall_2 = RetrievedContext(
        attraction_id=102,
        name="Diyaluma Falls",
        category="Waterfall",
        district="Badulla",
        structured_details={"height_m": 220, "difficulty": "Hard"},
        text_chunks=[],
        image_paths=[ScoredImage(image_path="https://example.com/diyaluma.jpg", score=0.88)]
    )

    builder = PromptBuilder()
    final_prompt = builder.build_prompt(
        user_query="Tell me about tall waterfalls in Badulla.",
        retrieved_data=[waterfall_2]
    )

    import json
    print(json.dumps(final_prompt, indent=2))
