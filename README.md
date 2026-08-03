# RAG_App
Multimodal RAG system for Sri Lanka Tourism sector

## Installation Guide

Follow these steps in order to set up and run the application locally.

### 1. Prerequisites
Make sure you have the following installed on your machine:
- Python 3.11
- Conda or Miniconda
- Docker Desktop
- Git

### 2. Clone the repository
```bash
git clone https://github.com/sakiththewmika/RAG_App.git
cd RAG_App
```

### 3. Create the Python environment
Create and activate the Conda environment from the provided environment file:
```bash
conda env create -f environment.yml
conda activate multimodal-rag
```

### 4. Start the required database services
The project uses Docker containers for PostgreSQL and Qdrant. Start them before running the app:
```bash
docker compose up -d
```

This will start:
- PostgreSQL on localhost:5435
- Qdrant on localhost:6333

### 5. Configure environment variables
Copy the example environment file and update it with your values:
```bash
copy .env-example .env
```

Then edit the .env file and set at least:
```env
DB_HOST=localhost
DB_PORT=5435
DB_NAME=rag_db
DB_USER=user
DB_PASSWORD=user
GROQ_API_KEY=your_groq_api_key_here
```

You must add your Groq API key in the .env file. You can get one from your Groq account and paste it into the GROQ_API_KEY field.

### 6. Initialize the database and vector stores
Run the setup script to create the PostgreSQL tables and Qdrant collections:
```bash
python setup_db.py
```

### 7. Ingest the tourism data
Before running the ingestion step, make sure your category data files are structured in the same way as the example file shown below. Each category should be provided as a JSON object containing entries like the waterfalls example, with fields such as name, category, district, province, text descriptions, and image paths.

Example format:
```json
{
  "Bambarakanda": {
    "name": "Bambarakanda Falls",
    "category": "waterfall",
    "district": "Badulla",
    "province": "Uva",
    "text_descriptions": [
      "Description of the attraction"
    ],
    "images": [
      {
        "path": "data/storage/waterfalls/images/Bambarakanda_1.jpg",
        "caption": "Example image caption"
      }
    ]
  }
}
```

Also make sure the images are saved under the corresponding folder structure, for example:
```text
data/storage/category_name/images/
```
So for waterfalls, the images should be stored in:
```text
data/storage/waterfalls/images/
```

Load the sample knowledge base into PostgreSQL and Qdrant:
```bash
python ingest_data.py
```

### 8. Run the application
Start the Streamlit web app:
```bash
streamlit run app.py
```

## Optional verification
You can also run a quick retrieval test:
```bash
python query.py <user_query>
```

