import base64
import os
from typing import List, Dict, Any
from src.models.retrieval import ScoredChunk, ScoredImage, RetrievedContext

class PromptBuilder:
    """
    Constructs a multimodal prompt for an LLM step-by-step.
    """
    def __init__(self, system_instruction: str = None):
        self.system_instruction = system_instruction or (
            "You are an expert AI travel assistant for Sri Lanka Tourism.\n"
            "Your task is to answer the user's query using ONLY the provided knowledge base context.\n"
            "1. Treat 'Structured Details' as absolute ground truth.\n"
            "2. Analyze provided images to enrich your descriptions.\n"
            "3. Do not invent information.\n"
            "4. Whenever you describe an attraction that has an Image URL provided, embed the image in your response using standard Markdown format: ![Attraction Name](image_url).\n"
        )
        self.content_blocks: List[Dict[str, Any]] = []

    # def start_context_section(self) -> 'PromptBuilder':
        # """Initializes the context section of the prompt."""
        # self.content_blocks.append({
        #     "type": "text",
        #     "text": "================ RETRIEVED KNOWLEDGE BASE CONTEXT ================\n"
        # })
        # return self

    # def end_context_section(self) -> 'PromptBuilder':
    #     """Closes the context section."""
    #     self.content_blocks.append({
    #         "type": "text",
    #         "text": "\n=================================================================\n"
    #     })
    #     return self

    def add_attraction_header(self, attraction: RetrievedContext, index: int) -> 'PromptBuilder':
        """Adds the header and structured SQL details for a specific attraction."""
        header_text = f"\n--- ATTRACTION {index}: {attraction.name} (ID: {attraction.attraction_id}) ---\n"
        
        if attraction.structured_details:
             header_text += "[Structured Details (SQL)]:\n"
             for key, value in attraction.structured_details.items():
                  # Format keys for readability (e.g., 'entrance_fee' -> 'Entrance Fee')
                  formatted_key = key.replace('_', ' ').title()
                  header_text += f"  * {formatted_key}: {value}\n"
        
        self.content_blocks.append({"type": "text", "text": header_text})
        return self

    def add_text_chunks(self, chunks: List[ScoredChunk]) -> 'PromptBuilder':
        """Adds vector database text descriptions."""
        if chunks:
            text_context = "[Descriptive Text (Vector DB)]:\n"
            for chunk in chunks:
                text_context += f"  * {chunk.text}\n"
            self.content_blocks.append({"type": "text", "text": text_context})
        return self

    def add_images(self, images: List[ScoredImage], attraction_name: str) -> 'PromptBuilder':
        """Processes and adds images as multimodal payload blocks."""
        if images:
            for img in images:
                image_payload = self._format_image_payload(img.image_path)
                if image_payload:
                    # Changed "type": "image" -> "type": "image_url" for LangChain/OpenAI standard
                    self.content_blocks.append({
                        "type": "image_url",
                        "image_url": image_payload
                    })
                    self.content_blocks.append({
                        "type": "text",
                        "text": f"^(Representative photo for '{attraction_name}'. Use this URL for Markdown: {img.image_path})\n"
                    })
        return self

    def _format_image_payload(self, image_source: str) -> Dict[str, Any]:
        """Helper to convert local images to base64 or return URLs."""
        if not image_source:
            return None
        if image_source.startswith(("http://", "https://")):
             return {"url": image_source}
        if os.path.exists(image_source):
             try:
                 with open(image_source, "rb") as img_file:
                     b64_encoded = base64.b64encode(img_file.read()).decode("utf-8")
                     ext = image_source.split(".")[-1].lower()
                     mime_type = "image/png" if ext == "png" else "image/jpeg"
                     return {"url": f"data:{mime_type};base64,{b64_encoded}"}
             except Exception as e:
                 print(f"Warning: Failed to encode image {image_source}: {e}")
        return None

    def build_prompt(self, user_query: str, retrieved_data: List[RetrievedContext]) -> List[Dict[str, Any]]:
        """
        The 'Director' method that orchestrates the building process.
        """
        # self.start_context_section()

        # Reset state on every new query execution
        self.content_blocks = []

        # Iterate through the multiple results (e.g., multiple waterfalls)
        for idx, item in enumerate(retrieved_data, 1):
             self.add_attraction_header(item, idx)
             
             if item.text_chunks:
                 self.add_text_chunks(item.text_chunks)
             elif not item.structured_details and item.image_paths:
                 self.content_blocks.append({
                     "type": "text", 
                     "text": "[Note]: No text description available. Rely on the attached photo."
                 })
                 
             self.add_images(item.image_paths, item.name)

        # self.end_context_section()

        # Prepend the user query to the constructed blocks
        user_message_content = [
            {"type": "text", "text": f"USER QUERY: {user_query}\n\n"}
        ] + self.content_blocks

        # Return the final message array formatted for VLM APIs (like OpenAI)
        return [
            {"role": "system", "content": self.system_instruction},
            {"role": "user", "content": user_message_content}
        ]
