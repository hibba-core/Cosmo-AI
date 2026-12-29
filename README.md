# Cosmo AI

## Overview

Cosmo AI is a domain-specific Retrieval-Augmented Generation (RAG) chatbot designed for astronomy and space-science education. It answers questions about planets, stars, galaxies, black holes, cosmology and space exploration by retrieving relevant information from a predefined knowledge base and using Google Gemini to generate responses.

This project is an individual Complex Computing Problem (CCP).

## Features

- Astronomy and space-science question answering
- Information about planets, moons, stars and galaxies
- Educational explanations of black holes and cosmology
- Information about space exploration and astronomical missions
- Interactive Streamlit chat interface
- Retrieval from JSON and CSV knowledge-base files
- Source-reference metadata stored with JSON records

## Technologies

| Technology | Purpose |
|---|---|
| Python | Application development |
| LangChain | RAG pipeline and LLM integration |
| Google Gemini | Response generation |
| Hugging Face | Local text embeddings |
| all-MiniLM-L6-v2 | Sentence embedding model |
| FAISS | Vector storage and similarity search |
| Streamlit | Web-based chatbot interface |
| Git and GitHub | Version control and source hosting |

## RAG Architecture

```text
JSON and CSV Knowledge Base
            |
     Document Loading
            |
       Text Splitting
            |
    Hugging Face Embeddings
            |
      FAISS Vector Store
            |
        User Question
            |
     Similarity Retrieval
            |
      Retrieved Context
            |
   Prompt + Google Gemini
            |
     Generated Response
            |
      Streamlit Interface
```

Embeddings and FAISS retrieval run locally. Google Gemini is accessed through a cloud API for response generation. The pipeline uses LangChain Expression Language (LCEL).

## RAG Configuration

| Parameter | Value |
|---|---|
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Chunk size | 200 tokens |
| Chunk overlap | 40 tokens |
| Retrieval method | Similarity search |
| Retrieved chunks (Top-K) | 6 |
| Supported data formats | JSON and CSV |

## Knowledge Base

The `data/` directory contains starter astronomy records in JSON and CSV format. These records are examples to help test the pipeline, not a comprehensive or professionally reviewed astronomy dataset.

- `astronomy_knowledge.json`: topic-based explanatory records.
- `celestial_objects.csv`: structured facts about selected celestial objects.

Suggested topics for expansion include the solar system, stellar evolution, galaxies, nebulae, black holes, cosmology, orbital mechanics, telescopes and space missions.

### Suggested authoritative sources

- [NASA](https://www.nasa.gov/)
- [NASA Science](https://science.nasa.gov/)
- [European Space Agency](https://www.esa.int/)
- [European Southern Observatory](https://www.eso.org/)
- [International Astronomical Union](https://www.iau.org/)

Verify each record against its original publication and retain the exact source URL when expanding the dataset.

## Project Structure

```text
Cosmo-AI/
├── data/
│   ├── astronomy_knowledge.json
│   └── celestial_objects.csv
├── app.py
├── rag.py
├── requirements.txt
├── README.md
├── .env.example
└── .gitignore
```

- `app.py`: Streamlit chatbot interface.
- `rag.py`: Document loading, splitting, embeddings, retrieval, prompt construction and response generation.
- `data/`: Astronomy knowledge base.
- `requirements.txt`: Python dependencies.
- `.env.example`: Template for required environment variables.
- `.gitignore`: Excludes credentials and generated files.

## Installation and Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Cosmo-AI.git
cd Cosmo-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on Windows Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
python -m pip check
```

### 4. Configure the Gemini API

Create a `.env` file in the project root using `.env.example` as a template:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=your_supported_gemini_model
```

Get an API key from [Google AI Studio](https://aistudio.google.com/apikey). Replace the model placeholder with a model identifier currently supported by your installed Gemini integration. Never commit your `.env` file.

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` if the browser does not open automatically. The embedding model may need to download on first use.

## Example Questions

- What is the difference between a star and a planet?
- How are black holes formed?
- Why is Pluto classified as a dwarf planet?
- What is the Milky Way?
- What happened during the Big Bang?
- How does the James Webb Space Telescope work?

## Limitations

- Responses depend on the quality and coverage of the knowledge base.
- Similarity-based retrieval may return irrelevant information.
- Generated responses are not guaranteed to be completely accurate.
- The starter dataset is small and must be expanded for broader coverage.
- The application does not provide real-time astronomical observations or live mission tracking.
- The English-focused embedding model may perform less effectively in other languages.
- Chat history is displayed but is not supplied to the RAG chain as conversational context.
- Internet access is required for Gemini API requests and the initial embedding-model download.
- Gemini API availability and usage limits may vary.
- Dependency versions are not fully pinned.

## Disclaimer

Cosmo AI is intended for educational and general informational purposes. Its responses should be checked against authoritative scientific publications for research or other high-accuracy uses.

## Deployment

Deployment on Streamlit Community Cloud is planned.

## Developer

Developed by Dua as an individual CCP project.
