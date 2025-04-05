# Data Analyst Bot

A Streamlit application that allows users to upload Excel files and ask questions about their data using OpenAI's GPT-4 model.

## Features

- Upload Excel files (.xlsx, .xls, .csv)
- Search across all uploaded files with natural language queries
- Visualize data with automatic chart generation
- Cross-file analysis for comparing data across multiple files
- MongoDB-backed for persistent storage

## Installation

1. Clone this repository
2. Install dependencies: `pip install -r requirements.txt`
3. Create a `.env` file with your API keys (see `.env.example`)
4. Run the app: `streamlit run app.py`

## Usage

1. Upload Excel files using the sidebar
2. Ask questions in natural language about your data
3. The AI will search across all your files to find relevant information

## Technologies

- Streamlit
- LangChain
- OpenAI GPT-4o
- MongoDB Vector Database
- Pandas