import torch 
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, AutoTokenizer, AutoModel
import dotenv

dotenv.load_dotenv()  # Load environment variables from .env file

class MultimodalEmbeddings:
    def __init__(self):
        self.device = (
            "mps"
            if torch.backends.mps.is_available()
            else "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.clip_model = CLIPModel.from_pretrained(
            "openai/clip-vit-base-patch32"
        ).to(self.device)

        self.clip_processor = CLIPProcessor.from_pretrained(
            "openai/clip-vit-base-patch32"
        )

        self.text_tokenizer = AutoTokenizer.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.text_model = AutoModel.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2"
        ).to(self.device)

    def embed_text(self, text: str) -> list[float]:
        """
        Embeds long text documents (up to 512 tokens) using the dedicated text model.
        Returns a 384-dimensional vector.
        """
        inputs = self.text_tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.text_model(**inputs)

        # Mean Pooling: Averages the token embeddings, ignoring padding tokens
        token_embeddings = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"].unsqueeze(-1).float()
        
        sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
        sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
        embedding = sum_embeddings / sum_mask

        # Normalize the final vector
        embedding = F.normalize(embedding, p=2, dim=1)

        return embedding.squeeze().cpu().tolist()

    def embed_image(self, file_path: str) -> list[float]:
        """
        Embeds short search queries (under 77 tokens) meant to find images.
        Returns a 512-dimensional vector to match the image database.
        """
        image = Image.open(file_path).convert("RGB")

        inputs = self.clip_processor(
            images=image,
            return_tensors="pt",
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.clip_model.vision_model(**inputs, return_dict=True)
            embedding = self.clip_model.visual_projection(outputs.pooler_output)

        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        
        return embedding.squeeze().cpu().tolist()

    def embed_text_for_image_search(self, text: str) -> List[float]:
        """
        Embeds short search queries (under 77 tokens) meant to find images.
        Returns a 512-dimensional vector to match the image database.
        """
        inputs = self.clip_processor(
            text=text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.clip_model.text_model(**inputs, return_dict=True)
            embedding = self.clip_model.text_projection(outputs.pooler_output)

        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        
        return embedding.squeeze().cpu().tolist()