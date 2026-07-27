# RAG_App
Multimodal RAG system for Sri Lanka Tourism sector


# Environment Setup

## Create and Activate the Environment
conda create -n multimodal-rag python=3.11 -y
conda activate multimodal-rag

## Install core binary packages safely via Conda channels
conda install -c conda-forge psycopg2 pillow requests -y

## Install specialized AI frameworks via pip
pip install chromadb langchain-core langchain-community

