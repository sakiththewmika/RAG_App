import torch 
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, AutoTokenizer, AutoModel
import dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

dotenv.load_dotenv()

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

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""]
        )

    def chunk_text(self, text: str) -> list[str]:
        if not text:
            return []
        return self.text_splitter.split_text(text)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embeds a batch of text chunks simultaneously (384d)."""
        if not texts:
            return []

        inputs = self.text_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.text_model(**inputs)

        token_embeddings = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"].unsqueeze(-1).float()
        
        sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
        sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
        embeddings = sum_embeddings / sum_mask

        embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu().tolist()

    def embed_images(self, file_paths: list[str]) -> list[list[float]]:
        """
        Embeds a batch of image files simultaneously.
        Returns a list of 512-dimensional vectors.
        """
        if not file_paths:
            return []

        # 1. Open all images in RGB format
        images = [Image.open(fp).convert("RGB") for fp in file_paths]

        # 2. Pass the list of images directly to CLIPProcessor
        inputs = self.clip_processor(
            images=images,
            return_tensors="pt"
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.clip_model.vision_model(**inputs, return_dict=True)
            embeddings = self.clip_model.visual_projection(outputs.pooler_output)

        # 3. Normalize across the vector dimension (dim=-1)
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

        # 4. Close image resources
        for img in images:
            img.close()

        # Returns a list of 512d vector arrays
        return embeddings.cpu().tolist()

    def embed_text_for_image_search(self, texts: list[str]) -> list[list[float]]:
        """
        Embeds a batch of short search queries meant to find images.
        Returns a list of 512-dimensional vectors.
        """
        if not texts:
            return []

        # Pass the list of text queries to CLIPProcessor
        inputs = self.clip_processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.clip_model.text_model(**inputs, return_dict=True)
            embeddings = self.clip_model.text_projection(outputs.pooler_output)

        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        
        return embeddings.cpu().tolist()