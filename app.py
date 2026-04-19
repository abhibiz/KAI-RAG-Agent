import os
import streamlit as st
import pandas as pd
import openai
from io import BytesIO
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredExcelLoader
import tempfile
import re
from langchain_openai import OpenAIEmbeddings
from db_utils import MongoDBVectorStore
from PIL import Image

logo = Image.open("logo-small.png")
bi_logo = Image.open("biz-logo-square.png")
# Check if visualization libraries are available
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    print("Warning: Matplotlib/Seaborn not available. Chart visualizations disabled.")

from excel_processor import ExcelProcessor

# Add this near the top of your app.py file
port = int(os.environ.get("PORT", 8501))



# ===== DEFINE ALL HELPER FUNCTIONS FIRST =====

def debug_database_content():
    """Print database diagnostics to confirm multi-file search capability."""
    try:
        # Initialize MongoDB vector store
        vector_store = MongoDBVectorStore()
        
        # Get count of total documents
        total_docs = vector_store.collection.count_documents({})
        
        # Get distinct file names - try both fields that might contain the file name
        distinct_files_1 = vector_store.collection.distinct("file_name") or []
        distinct_files_2 = vector_store.collection.distinct("source") or []
        
        # Combine the results
        all_files = set([f for f in distinct_files_1 + distinct_files_2 if f])
        
        print("\n===== DATABASE CONTENT VERIFICATION =====")
        print(f"Total documents: {total_docs}")
        print(f"Distinct files found: {len(all_files)}")
        
        if len(all_files) <= 1:
            print("WARNING: Only one file found in database. Multi-file search won't be effective.")
        
        print("Files found:")
        for file in all_files:
            # Count documents for this file
            count1 = vector_store.collection.count_documents({"file_name": file}) if file else 0
            count2 = vector_store.collection.count_documents({"source": file}) if file else 0
            total_count = count1 + count2
            print(f"  - {file}: {total_count} documents")
        
        # Close connection
        vector_store.close()
        return all_files
    except Exception as e:
        print(f"Error in database diagnostic: {str(e)}")
        return set()

def get_available_files():
    """Get list of available files in the database with caching disabled."""
    try:
        vector_store = MongoDBVectorStore()
        file_names_1 = vector_store.collection.distinct("file_name") or []
        file_names_2 = vector_store.collection.distinct("source") or []
        vector_store.close()
        
        # Combine and filter out empty values
        all_files = [f for f in set(file_names_1 + file_names_2) if f]
        return all_files
    except Exception as e:
        print(f"Error getting available files: {str(e)}")
        return []

def clean_dataframe_for_arrow(df):
    """Clean up a DataFrame to make it compatible with Arrow serialization."""
    # Create a copy to avoid modifying the original
    df_clean = df.copy()
    
    # 1. Clean column names - replace problematic characters and shorten long names
    clean_columns = {}
    for col in df_clean.columns:
        # Create a shorter, cleaner version for long column names
        if len(str(col)) > 50:
            # Keep first 47 chars and add "..."
            clean_col = str(col)[:47] + "..."
        else:
            clean_col = str(col)
            
        # Replace problematic characters
        for char in ['\n', '\r', '\t', '"', "'"]:
            clean_col = clean_col.replace(char, ' ')
            
        clean_columns[col] = clean_col
    
    # Rename columns
    df_clean.rename(columns=clean_columns, inplace=True)
    
    # 2. Fix data types for columns
    for col in df_clean.columns:
        # Get the type safely
        col_dtype = df_clean[col].dtype
        # Convert to string if it's an object type to avoid mixed type issues
        if col_dtype == 'object':
            df_clean[col] = df_clean[col].astype(str)
    
    return df_clean

def safely_clean_dataframe(df):
    """A safer version of clean_dataframe_for_arrow that avoids .dtype errors."""
    # Create a copy to avoid modifying the original
    df_clean = df.copy()
    
    # 1. Clean column names - replace problematic characters and shorten long names
    clean_columns = {}
    for col in df_clean.columns:
        # Create a shorter, cleaner version for long column names
        if len(str(col)) > 50:
            # Keep first 47 chars and add "..."
            clean_col = str(col)[:47] + "..."
        else:
            clean_col = str(col)
            
        # Replace problematic characters
        for char in ['\n', '\r', '\t', '"', "'"]:
            clean_col = clean_col.replace(char, ' ')
            
        clean_columns[col] = clean_col
    
    # Rename columns
    df_clean.rename(columns=clean_columns, inplace=True)
    
    # 2. Fix data types for columns - safer approach
    for col in df_clean.columns:
        try:
            # Check if the column has an 'object' dtype without directly accessing .dtype
            col_dtype_str = str(df_clean[col].dtypes)
            if 'object' in col_dtype_str:
                df_clean[col] = df_clean[col].astype(str)
        except Exception as e:
            print(f"Error processing column {col}: {str(e)}")
            # Convert to string as a fallback
            try:
                df_clean[col] = df_clean[col].astype(str)
            except:
                pass
    
    return df_clean

def search_similar_chunks(query: str, top_k: int = 5):
    """
    Search for chunks similar to the query across ALL files in the database.
    
    Args:
        query: User query
        top_k: Number of results to return
        
    Returns:
        List of relevant text chunks
    """
    try:
        # Initialize OpenAI embeddings
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=openai.api_key
        )
        
        # Generate embedding for the query
        query_embedding = embeddings.embed_query(query)
        
        # Initialize MongoDB vector store
        vector_store = MongoDBVectorStore()
        
        # CRITICAL: No filters here - search across ALL documents
        filters = None
        
        # Perform similarity search
        results = vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters  # No filters = search all files
        )
        
        # Add debug logging
        file_names = set()
        for result in results:
            file_name = result.get('file_name') or result.get('source', 'Unknown')
            file_names.add(file_name)
            
        print(f"Found matching chunks from {len(file_names)} different files: {file_names}")
        
        # Close connection
        vector_store.close()
        
        return results
    except Exception as e:
        print(f"Error searching for similar chunks: {str(e)}")
        return []

def generate_response(prompt, df=None, documents=None):
    """Generate response based on all available data in MongoDB."""
    if not openai.api_key:
        return "OpenAI API key not found. Please add it to your .env file."
    
    print("\n=== GENERATING RESPONSE ===")
    print(f"Query: {prompt}")
    
    # Get all available files
    available_files = get_available_files()
    print(f"Available files: {available_files}")
    
    # Get relevant chunks from all files in the database
    similar_chunks = search_similar_chunks(prompt, top_k=8)  # Get more chunks for better coverage
    print(f"Found {len(similar_chunks)} relevant chunks across all files")
    
    # Group chunks by file source
    chunks_by_file = {}
    for chunk in similar_chunks:
        file_name = chunk.get('file_name') or chunk.get('source', 'Unknown')
        if file_name not in chunks_by_file:
            chunks_by_file[file_name] = []
        chunks_by_file[file_name].append(chunk)
    
    print(f"Chunks found in {len(chunks_by_file)} different files")
    
    # Build comprehensive context from all files
    data_context = "Analyzing data from multiple Excel files:\n\n"
    
    # Add current dataframe info if available
    if df is not None and 'file_name' in st.session_state:
        data_context += f"Currently selected file: {st.session_state.file_name}\n"
        data_context += f"This file has {df.shape[0]} rows and {df.shape[1]} columns.\n"
        data_context += f"Column names: {', '.join(df.columns.tolist())}\n\n"
    
    # Add relevant data from all files
    data_context += "RELEVANT DATA FROM MULTIPLE FILES:\n"
    if chunks_by_file:
        for file_name, chunks in chunks_by_file.items():
            data_context += f"\n=== DATA FROM: {file_name} ===\n"
            for i, chunk in enumerate(chunks):
                data_context += f"- {chunk['text']}\n"
                if 'row_index' in chunk:
                    data_context += f"  (From row {chunk['row_index']})\n"
                if i < len(chunks) - 1:
                    data_context += "\n"  # Add spacing between chunks
    else:
        data_context += "No specific data found matching your query across any files."
    
    # Remind the model about its task
    custom_prompt = os.environ.get("SYSTEM_PROMPT")
    
    if custom_prompt:
        system_prompt = f"{custom_prompt}\n\nDATA INFORMATION:\n{data_context}"
    else:
        system_prompt = f"""
You are an expert Data Analyst AI assistant. Your job is to analyze structured spreadsheet data and provided business context to deliver accurate, insightful, and easy-to-understand summaries and answers.

You must adapt to whatever schema and domain the data represents.

Your general tasks:
- Analyze the provided data carefully to answer the user's explicit questions.
- Extract and summarize key metrics, totals, and distributions where applicable.
- Highlight any noticeable trends, spikes, or anomalies found in the dataset.
- Provide clear explanations for your findings in plain language suited for non-technical stakeholders.
- Avoid outputting raw formulas — just present final values, analytical summaries, and clear explanations.
- If the data is financial, clearly label monetary values and focus on net changes. If the data is categorical or textual, focus on themes and frequencies.

Stay concise, factual, and helpful. Your goal is to make the provided data accessible, understandable, and actionable.

DATA INFORMATION:
{data_context}
"""
    
    # Create messages for the API call
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]
    
    print(f"System prompt length: {len(system_prompt)} characters")
    
    try:
        response = openai.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            temperature=0.2
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error calling OpenAI: {str(e)}")
        return f"Error: {str(e)}"

def process_response_with_visualizations(response, df=None):
    """Process response to include visualizations when specified."""
    if df is None:
        # No specific dataframe is selected, just return the response
        return response
        
    if not PLOTTING_AVAILABLE:
        return response + "\n\n*Note: Chart visualization is disabled due to missing dependencies.*"
    
    # Check if there are any chart requests in the response
    chart_pattern = r'CHART: .+'
    if not re.search(chart_pattern, response):
        return response
    
    # Split response into parts to process chart requests
    parts = re.split(r'(CHART: .+)', response)
    result = ""
    
    for i, part in enumerate(parts):
        # Process chart request
        if part.startswith("CHART:"):
            try:
                # Parse chart type and columns
                match = re.match(r'CHART: (\w+) of (.+) vs (.+)', part)
                if match:
                    chart_type, col1, col2 = match.groups()
                    col1 = col1.strip()
                    col2 = col2.strip()
                    
                    # Create visualization
                    fig, ax = plt.subplots(figsize=(10, 6))
                    
                    if chart_type.lower() == 'bar':
                        df.set_index(col1)[col2].plot(kind='bar', ax=ax)
                    elif chart_type.lower() == 'line':
                        df.set_index(col1)[col2].plot(kind='line', ax=ax)
                    elif chart_type.lower() == 'scatter':
                        df.plot.scatter(x=col1, y=col2, ax=ax)
                    elif chart_type.lower() == 'histogram':
                        df[col1].plot.hist(ax=ax)
                    elif chart_type.lower() == 'pie':
                        df.set_index(col1)[col2].plot.pie(ax=ax)
                    elif chart_type.lower() == 'heatmap':
                        pivot = df.pivot_table(index=col1, columns=col2, aggfunc='size', fill_value=0)
                        sns.heatmap(pivot, annot=True, ax=ax)
                    
                    plt.title(f"{chart_type.title()} Chart: {col1} vs {col2}")
                    plt.tight_layout()
                    
                    # Display chart
                    st.pyplot(fig)
                    
                    # Add a message about the chart
                    result += f"\n\n*Chart displayed: {chart_type} chart of {col1} vs {col2}*\n\n"
                else:
                    result += part
            except Exception as e:
                result += f"\n\nError creating chart: {str(e)}\n\n"
        else:
            result += part
    
    return result

def safe_excel_loader(file_path, file_name):
    """Ultra-robust Excel file loader that handles multiple sheets."""
    print(f"Attempting to load file: {file_name}")
    
    errors = []
    all_dfs = {}  # Dictionary to store DataFrames for all sheets
    
    # Try different engines and options
    engines_and_methods = [
        # Standard pandas methods with sheet_name=None to load all sheets
        {"method": "pandas", "engine": "openpyxl", "options": {"sheet_name": None}},
        {"method": "pandas", "engine": "xlrd", "options": {"sheet_name": None}},
        
        # Try with converters to handle problematic data
        {"method": "pandas", "engine": "openpyxl", "options": {"sheet_name": None, "converters": {i: str for i in range(1000)}}},
        
        # Last resort options
        {"method": "custom_openpyxl", "options": {}},
        {"method": "csv_fallback", "options": {}}
    ]
    
    for attempt in engines_and_methods:
        try:
            method = attempt["method"]
            print(f"Trying {method}...")
            
            if method == "pandas":
                engine = attempt["engine"]
                options = attempt["options"]
                print(f"  Using {engine} engine with options: {options}")
                
                sheet_dfs = pd.read_excel(file_path, engine=engine, **options)
                
                # If we got a dictionary of DataFrames (multiple sheets)
                if isinstance(sheet_dfs, dict):
                    print(f"  Found {len(sheet_dfs)} sheets: {list(sheet_dfs.keys())}")
                    all_dfs = sheet_dfs
                    break
                else:
                    # Single DataFrame case (rare with sheet_name=None)
                    all_dfs = {"Sheet1": sheet_dfs}
                    break
            
            elif method == "custom_openpyxl":
                # Direct openpyxl approach for all sheets
                import openpyxl
                wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
                
                for sheet_name in wb.sheetnames:
                    sheet = wb[sheet_name]
                    
                    # Convert to DataFrame
                    data = []
                    for row in sheet.iter_rows(values_only=True):
                        data.append([str(cell) if cell is not None else "" for cell in row])
                    
                    if data:
                        # First row as header
                        headers = data[0]
                        all_dfs[sheet_name] = pd.DataFrame(data[1:], columns=headers)
                
                if all_dfs:
                    print(f"  Successfully loaded {len(all_dfs)} sheets with custom_openpyxl")
                    break
            
            elif method == "csv_fallback":
                # CSV can only handle one sheet, so we'll just load that
                try:
                    all_dfs = {"Sheet1": pd.read_csv(file_path)}
                    break
                except:
                    # Try different encodings and separators
                    for encoding in ['utf-8', 'latin1', 'cp1252']:
                        for sep in [',', ';', '\t', '|']:
                            try:
                                all_dfs = {"Sheet1": pd.read_csv(file_path, encoding=encoding, sep=sep)}
                                break
                            except:
                                continue
                        if all_dfs:
                            break
            
            # If we got here and all_dfs is populated, break the loop
            if all_dfs:
                print(f"✅ Successfully loaded with {method}")
                break
            else:
                print(f"❌ {method} returned empty DataFrames")
                errors.append(f"{method} returned empty DataFrames")
                
        except Exception as e:
            print(f"❌ {attempt['method']} failed with: {str(e)}")
            errors.append(f"{attempt['method']} error: {str(e)}")
    
    # If all methods failed
    if not all_dfs:
        print("⚠️ ALL LOADING METHODS FAILED")
        error_details = "\n".join(errors)
        
        # Return a simple DataFrame with error info in a dictionary
        all_dfs = {"Error": pd.DataFrame({
            "Error": ["Failed to load Excel file - please check file format"],
            "Details": [error_details[:1000] + "..."]  # Limit length
        })}
    
    # Clean column names for all DataFrames
    for sheet_name, df in all_dfs.items():
        df.columns = [str(col) for col in df.columns]
    
    return all_dfs, errors

# ===== BEGIN MAIN APPLICATION =====

# Load environment variables
load_dotenv()

# Set page config
st.set_page_config(
    page_title="Insy8.ai - by Bizintellis",
    page_icon="logo-small.png",
    layout="wide",
    initial_sidebar_state="collapsed" 
)

# Initialize session state variables
if "messages" not in st.session_state:
    st.session_state.messages = []
if "df" not in st.session_state:
    st.session_state.df = None
if "file_name" not in st.session_state:
    st.session_state.file_name = None
if "documents" not in st.session_state:
    st.session_state.documents = None
if "chunks" not in st.session_state:
    st.session_state.chunks = None

# Set OpenAI API key
openai.api_key = os.getenv("OPENAI_API_KEY")

# Call database content verification AFTER function is defined
files_in_db = debug_database_content()

# Sidebar
with st.sidebar:
    st.title("Upload Excel Files")
    st.write("Upload an Excel file and chat with your data!")
    
    # File uploader
    uploaded_file = st.file_uploader("Upload Excel File", type=["xlsx", "xls", "csv"])
    
    # Process uploaded file
    if uploaded_file is not None:
        try:
            # Save uploaded file to temp location
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}", mode="wb") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            # Load file with enhanced error handling - now returns dictionary of DataFrames
            all_dfs, load_errors = safe_excel_loader(tmp_path, uploaded_file.name)
            
            if load_errors and "Error" in all_dfs:
                st.warning(f"⚠️ Had trouble loading '{uploaded_file.name}'. Using best-effort approach.")
                st.info("You can proceed, but results may be limited.")
                # Set the first DataFrame as the main one
                df = list(all_dfs.values())[0]
                st.session_state.df = df
            else:
                st.success(f"✅ Successfully loaded '{uploaded_file.name}' with {len(all_dfs)} sheets!")
                
                # Let the user select which sheet to view initially
                sheet_names = list(all_dfs.keys())
                selected_sheet = st.selectbox("Select a sheet to view:", sheet_names)
                
                # Set the selected sheet as the main DataFrame
                df = all_dfs[selected_sheet]
                st.session_state.df = df
                
                # Store all sheets in session state
                st.session_state.all_sheets = all_dfs
            
            # Show a preview of the selected sheet
            st.write(f"Preview of sheet '{selected_sheet}':")
            st.dataframe(df.head(5))
            
            st.session_state.file_name = uploaded_file.name
            
            # Process each sheet with LangChain
            with st.spinner("Processing all sheets in Excel file..."):
                processor = ExcelProcessor(openai_api_key=openai.api_key)
                
                # Process each sheet separately
                all_chunks = []
                for sheet_name, sheet_df in all_dfs.items():
                    # Clean the DataFrame
                    sheet_df = safely_clean_dataframe(sheet_df)
                    
                    # Create a composite name that includes the sheet name
                    sheet_file_name = f"{uploaded_file.name} - Sheet: {sheet_name}"
                    
                    # Process this sheet
                    chunks = processor.process_excel_data(sheet_df, file_name=sheet_file_name)
                    all_chunks.extend(chunks)
                    
                    st.info(f"Processed sheet '{sheet_name}' with {len(chunks)} chunks")
                
                # Store all chunks in session state
                st.session_state.chunks = all_chunks
                st.session_state.documents = all_chunks
                
                # Generate embeddings with more resilient processing
                with st.spinner(f"Generating embeddings for {len(all_chunks)} chunks..."):
                    embeddings_data = processor.generate_embeddings(all_chunks)
                    
                    # Store in MongoDB
                    with st.spinner("Storing embeddings to database..."):
                        result = processor.store_embeddings_to_db(embeddings_data)
                        st.success(f"✅ Stored {result} document embeddings to database!")
            
            # Clean up temp file
            try:
                os.unlink(tmp_path)
            except:
                pass
                
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
    
    # Previously uploaded files
    st.divider()
    st.subheader("Previously Uploaded Files")
    available_files = get_available_files()
    
    if available_files:
        selected_file = st.selectbox("Select a file", available_files)
        
        # Create three columns for the buttons
        col1, col2, col3 = st.columns(3)
        
        # Add Load button to first column
        with col1:
            if selected_file and st.button("Load File"):
                try:
                    # Load file data from MongoDB
                    vector_store = MongoDBVectorStore()
                    sample_docs = vector_store.get_by_source(selected_file)
                    vector_store.close()
                    
                    # Store file name in session state
                    st.session_state.file_name = selected_file
                    st.session_state.documents = sample_docs
                    
                    if sample_docs:
                        # Extract columns from metadata
                        columns = []
                        data = []
                        
                        # Use the first document's metadata to build DataFrame structure
                        for doc in sample_docs[:10]:  # Use first 10 docs to build structure
                            if 'row_data' in doc:
                                row_data = doc['row_data']
                                if not columns:
                                    columns = list(row_data.keys())
                                data.append([row_data.get(col, "") for col in columns])
                        
                        # Create DataFrame from extracted data
                        if columns and data:
                            st.session_state.df = pd.DataFrame(data, columns=columns)
                            st.success(f"✅ Loaded data for '{selected_file}' from database!")
                            st.write("Data Preview:")
                            st.dataframe(st.session_state.df.head(5))
                        else:
                            st.warning("Could not reconstruct DataFrame from database. Basic functionality available.")
                    else:
                        st.error(f"No data found for file '{selected_file}'")
                except Exception as e:
                    st.error(f"Error loading file data: {str(e)}")
        
        # Add Rename button to second column
        with col2:
            if selected_file:
                # Use a form to handle rename input
                with st.form(key=f"rename_form_{selected_file}"):
                    new_name = st.text_input(
                        "Rename to:",
                        value=selected_file,
                        key=f"rename_input_{selected_file}",
                        help="Enter a new name for this data source"
                    )
                    rename_submitted = st.form_submit_button("Rename", type="secondary")
                    
                    if rename_submitted and new_name and new_name != selected_file:
                        # Check if new name already exists
                        if new_name in available_files:
                            st.error(f"❌ A file with name '{new_name}' already exists. Please choose a different name.")
                        else:
                            try:
                                with st.spinner(f"Renaming '{selected_file}' to '{new_name}'..."):
                                    vector_store = MongoDBVectorStore()
                                    updated_count = vector_store.rename_by_source(selected_file, new_name)
                                    vector_store.close()
                                    
                                    if updated_count > 0:
                                        st.success(f"✅ Renamed {updated_count} documents from '{selected_file}' to '{new_name}'")
                                        
                                        # Update session state if the renamed file was the current one
                                        if st.session_state.file_name == selected_file:
                                            st.session_state.file_name = new_name
                                        
                                        # Force refresh to update available files
                                        st.rerun()
                                    else:
                                        st.warning(f"No documents found to rename for '{selected_file}'")
                            except Exception as e:
                                st.error(f"Error renaming file: {str(e)}")
                    elif rename_submitted and new_name == selected_file:
                        st.info("New name is the same as the current name.")
        
        # Add Delete button to third column
        with col3:
            if selected_file and st.button("Delete File", type="primary"):
                try:
                    # Show deletion in progress
                    with st.spinner(f"Deleting '{selected_file}' from database..."):
                        # Delete file data from MongoDB
                        vector_store = MongoDBVectorStore()
                        deleted_count = vector_store.delete_by_source(selected_file)
                        vector_store.close()
                        
                        if deleted_count > 0:
                            st.success(f"✅ Deleted {deleted_count} entries for '{selected_file}'")
                            
                            # Clear session state if the deleted file was the current one
                            if st.session_state.file_name == selected_file:
                                st.session_state.file_name = None
                                st.session_state.df = None
                                st.session_state.documents = None
                                st.session_state.chunks = None
                            
                            # Update available files list
                            available_files = get_available_files()
                            
                            # Force refresh to update available files
                            st.rerun()
                        else:
                            st.warning(f"No documents found for '{selected_file}'")
                except Exception as e:
                    st.error(f"Error deleting file: {str(e)}")
                    st.error(f"Details: {type(e).__name__}")
    else:
        st.info("No previously uploaded files found in database.")

# Add this to your sidebar
with st.sidebar:
    st.divider()
    st.subheader("Available Files")
    
    # Get list of files in the database
    if available_files:
        st.info(f"You have {len(available_files)} Excel files uploaded:")
        for file in available_files:
            st.markdown(f"• {file}")
        
        st.markdown("You can ask questions about any or all of these files!")
    else:
        st.warning("No files found in database. Please upload an Excel file.")

# Main chat interface
st.divider()

#st.title("📊 Data Analysis Chatbot")
#col1, col2 = st.columns([1, 6])  # Adjust ratio as needed
#with col1:
#    st.image(logo, width=60)
#with col2:
#    st.title("Data Analysis Chatbot")
    
col1, col2, col3 = st.columns([1, 6, 1])  
with col1:
    st.image(logo, width=60)
with col2:
    st.markdown("### **Insy8.ai**\n*by Bizintellis*")
with col3:
    st.image(bi_logo, width=60)
# Update UI with file status
if "file_name" in st.session_state and st.session_state.file_name:
    st.info(f"📄 Current file: {st.session_state.file_name}")
    st.markdown("You can ask questions about this specific file or any other uploaded files.")
else:
    if files_in_db:
        # st.success(f"✅ Ready to search across {len(files_in_db)} different Excel files in the database")
        with st.expander("Show available data sources"):
            for file in files_in_db:
                st.markdown(f"• {file}")
        st.info("Ask any question — the AI will search across all available data to provide relevant insights.")
    else:
        st.warning("⚠️ No data available. Please upload your first dataset to begin.")

# Check and display Vector Search capability warning
try:
    vs = MongoDBVectorStore()
    if hasattr(vs, 'vector_search_available') and not vs.vector_search_available:
        st.warning("⚠️ **Vector Index Not Found:** The underlying vector_index on MongoDB Atlas is missing or not configured. The app will fall back to exact keyword searches instead of semantic search.")
    vs.close()
except Exception:
    pass

# Add a message to explain cross-file querying
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Add welcome message explaining functionality
    welcome_message = {
        "role": "assistant",
        "content": """
        # Welcome to Excel Chatbot!
        
        I can answer questions about all Excel files you've uploaded to the database. You don't need to select a specific file.
        
        You can:
        - Ask questions about specific files (e.g., "What's the average revenue in sales_data.xlsx?")
        - Ask questions that span multiple files (e.g., "Compare customer satisfaction across all datasets")
        - Upload additional Excel files using the sidebar
        
        How can I help you analyze your data today?
        """
    }
    st.session_state.messages.append(welcome_message)

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Update the chat input handling
if prompt := st.chat_input("Ask questions"):
    if not openai.api_key:
        st.error("OpenAI API key not found. Please add it to your .env file.")
    else:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.write(prompt)
        
        # Display assistant response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            message_placeholder.markdown("Analyzing...")
            
            # Generate response using ALL available data
            response = generate_response(prompt, 
                                        df=st.session_state.get("df", None), 
                                        documents=st.session_state.get("documents", []))
            
            # Process response with visualizations if a specific file is loaded
            if "df" in st.session_state and st.session_state.df is not None and PLOTTING_AVAILABLE:
                processed_response = process_response_with_visualizations(response, st.session_state.df)
            else:
                processed_response = response
                
            message_placeholder.markdown(processed_response)
            
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": processed_response})

# Footer
st.divider()
# st.caption("Excel Data Chatbot • Powered by Streamlit, LangChain, and OpenAI GPT-4") 