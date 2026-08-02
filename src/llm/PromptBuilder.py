import base64
import os
import io
from PIL import Image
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

    def add_attraction_header(self, attraction: RetrievedContext, index: int) -> 'PromptBuilder':
        """Adds structured SQL details, skipping empty or irrelevant fields."""
        header_text = f"\n--- {index}: {attraction.name} ---\n"
        
        if attraction.structured_details:
             header_text += "[Data]:\n"
             # Keys to ignore to save tokens
             ignore_keys = {"id", "category"} 
             
             for key, value in attraction.structured_details.items():
                  # Skip empty values or irrelevant keys
                  if value is None or str(value).strip() == "" or key in ignore_keys:
                      continue
                      
                  formatted_key = key.replace('_', ' ').title()
                  if hasattr(value, "value"):
                      value = value.value
                  header_text += f" * {formatted_key}: {value}\n"
        
        self.content_blocks.append({"type": "text", "text": header_text})
        return self

    def add_text_chunks(self, chunks: List[ScoredChunk]) -> 'PromptBuilder':
        """Adds vector database text descriptions."""
        if chunks:
            text_context = "[Text]:\n"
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
                    self.content_blocks.append({
                        "type": "image_url",
                        "image_url": image_payload
                    })
                    self.content_blocks.append({
                        "type": "text",
                        "text": f"^(MD URL: {img.image_path})\n" # Minified Markdown instruction
                    })
        return self

    def _format_image_payload(self, image_source: str, max_size: int = 512) -> Dict[str, Any]:
        """Converts local images to base64, resizing them first to heavily reduce token cost."""
        if not image_source:
            return None
            
        if image_source.startswith(("http://", "https://")):
             return {"url": image_source}
             
        if os.path.exists(image_source):
             try:
                 with Image.open(image_source) as img:
                     # Convert to RGB to avoid alpha channel issues in JPEG
                     if img.mode != 'RGB':
                         img = img.convert('RGB')
                     
                     # Thumbnail resizes in-place and maintains aspect ratio
                     img.thumbnail((max_size, max_size))
                     
                     # Save to a bytes buffer
                     buffered = io.BytesIO()
                     # JPEG compresses much smaller than PNG
                     img.save(buffered, format="JPEG", quality=85) 
                     
                     b64_encoded = base64.b64encode(buffered.getvalue()).decode("utf-8")
                     
                     # For APIs like OpenAI, adding detail="low" forces a cheaper token tier
                     return {
                         "url": f"data:image/jpeg;base64,{b64_encoded}",
                         "detail": "low" 
                     }
             except Exception as e:
                 print(f"Warning: Failed to process image {image_source}: {e}")
        return None

    def build_prompt(
            self, 
            user_query: str, 
            retrieved_data: List[RetrievedContext],
            chat_history: List[Any] = None
            ) -> List[Dict[str, Any]]:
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
                     "text": "[Note]: No text. See photo."
                 })
                 
             self.add_images(item.image_paths, item.name)

        user_message_content = [
            {"type": "text", "text": f"USER QUERY: {user_query}\n\n"}
        ] + self.content_blocks

        # Assemble the full message list
        messages = [
            {"role": "system", "content": self.system_instruction}
        ]
        # 4. Inject Chat History
        # If your history contains LangChain BaseMessage objects (HumanMessage, AIMessage),
        # or raw dicts, you append them here between system and the new query.
        if chat_history:
            for msg in chat_history:
                # print(f"Appending chat history message: {msg}")
                # Handle both raw dictionaries and LangChain BaseMessage objects
                if isinstance(msg, dict):
                    messages.append(msg)
                elif hasattr(msg, 'type') and hasattr(msg, 'content'):
                    # Convert LangChain message types (human, ai) to standard roles
                    role = "user" if msg.type == "human" else "assistant"
                    messages.append({"role": role, "content": msg.content})

        # 5. Append the current query and context
        messages.append({"role": "user", "content": user_message_content})
        # print(messages)
        return messages