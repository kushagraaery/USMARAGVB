# streamlit
# pandas
# python-dotenv
# requests
# google-generativeai
# sentence-transformers
# faiss-cpu
# openpyxl
# xlsxwriter

import google.generativeai as genai
import streamlit as st
import pandas as pd
from io import BytesIO
import os
from dotenv import load_dotenv
import base64
import requests
import json
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import streamlit.components.v1 as com
import time

# --- New RAG / Embedding imports ---
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")  # Set this in your .env file or directly replace it
genai.configure(api_key=GEMINI_API_KEY)

st.set_page_config(page_title="Pharma Q&A Generator", page_icon="💊")

# ---------- Inline CSS for styling ----------
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap');
            
            html, body, [class*="st-"], .main, .block-container {
                font-family: 'Poppins', sans-serif;
                color: #333;
            }
        /* Main content area - white background */
        body {
            background-color: #ffffff;
            font-family: "Arial", sans-serif;
        }
        
        /* Sidebar (Navigation Menu) - blue background */
        [data-testid="stSidebar"] {
            background-color: #000C66 !important; /* Blue background */
        }

        /* Sidebar text color (optional: white for contrast) */
        [data-testid="stSidebar"] * {
            color: white !important;
        }
        
        .main-header {
            font-size: 2rem;
            color: #FF4500;
            text-align: center;
            margin-bottom: 5rem;
            animation: fadeIn 6s;
        }

        .fadeIn {
            animation: fadeIn 2s;
        }

        @keyframes fadeIn {
            from { opacity: 0; }
            to { opacity: 1; }
        }
    </style>
""", unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.image("https://naf.org/wp-content/uploads/2024/04/incedo-logo-01.png", width=100)  # Adjust width as needed
st.sidebar.title("Main Menu")
page = st.sidebar.radio("", ["Research based First Draft", "Querying Engine", "Pharma Insights Chatbot"])

# ----------------- RAG / Vector DB CONFIG -----------------
# Embeddings model and FAISS config
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # sentence-transformers
EMBEDDING_DIM = 384  # dimension for all-MiniLM-L6-v2
TOP_K = 4  # number of retrieved chunks to include in prompt

# instantiate embedder once and cache in session_state
if "embedder" not in st.session_state:
    try:
        st.session_state.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception as e:
        st.error(f"Failed to load embedding model '{EMBEDDING_MODEL_NAME}': {e}")
        # keep going (user environment may install later)

# helper to convert df row -> text chunk
def row_to_text(row: pd.Series) -> str:
    parts = [f"Society Name: {row.get('Society Name','') }"]
    for col in row.index:
        if col == "Society Name":
            continue
        parts.append(f"{col}: {row[col]}")
    return " | ".join(parts)

# build FAISS index from DataFrame and store in session_state
def build_faiss_index(df: pd.DataFrame):
    if df is None or df.empty:
        st.session_state["faiss_index"] = None
        st.session_state["index_id_to_meta"] = {}
        return

    texts = [row_to_text(r) for _, r in df.iterrows()]

    embedder = st.session_state.get("embedder")
    if embedder is None:
        # Attempt to load again
        try:
            st.session_state.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
            embedder = st.session_state.embedder
        except Exception as e:
            st.error(f"Embedding model not available: {e}")
            st.session_state["faiss_index"] = None
            st.session_state["index_id_to_meta"] = {}
            return

    embeddings = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    # normalize for cosine similarity with inner product
    faiss.normalize_L2(embeddings)

    # create index
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(embeddings)

    id_to_meta = {}
    for i, (_, row) in enumerate(df.iterrows()):
        id_to_meta[i] = {"text": texts[i], "row": row.to_dict()}

    st.session_state["faiss_index"] = index
    st.session_state["index_id_to_meta"] = id_to_meta
    st.session_state["last_index_build_df_shape"] = df.shape
    st.session_state["last_index_build"] = time.time()

# retrieval function using FAISS
def retrieve_similar_chunks(query: str, top_k: int = TOP_K):
    index = st.session_state.get("faiss_index")
    if index is None or index.ntotal == 0:
        return []
    embedder = st.session_state.get("embedder")
    if embedder is None:
        return []
    q_emb = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, top_k)
    passages = []
    id_to_meta = st.session_state.get("index_id_to_meta", {})
    for idx in I[0]:
        meta = id_to_meta.get(int(idx))
        if meta:
            passages.append(meta["text"])
    return passages

# RAG generator that uses retrieved passages + Gemini
def rag_generate_response(user_query: str, df_context: pd.DataFrame, top_k: int = TOP_K, model_name: str = "gemini-2.0-flash"):
    # ensure index exists/up-to-date
    if ("last_index_build_df_shape" not in st.session_state) or (st.session_state.get("last_index_build_df_shape") != (df_context.shape if df_context is not None else (0,0))):
        build_faiss_index(df_context)

    retrieved = retrieve_similar_chunks(user_query, top_k=top_k)

    if retrieved:
        context_text = "Relevant report excerpts (from consolidated report):\n"
        for i, p in enumerate(retrieved, start=1):
            context_text += f"[{i}] {p}\n"
    else:
        context_text = "No relevant passages found in the consolidated report."

    prompt = f"""
You are an assistant answering questions about a consolidated pharmaceutical societies report.
First, always try to answer using ONLY the facts present in the provided 'Relevant report excerpts' below.
If the question cannot be answered from the excerpts, you may provide a concise answer using your general knowledge, but clearly label it as 'General knowledge:' and avoid inventing facts about the report.

{context_text}

User Question: {user_query}

Answer succinctly, mention which excerpt (by number) you used if you used report data. If you used general knowledge, prefix the answer with "General knowledge:".
"""

    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(prompt)
        return response.text.strip() if response else "I'm unable to generate a response at the moment."
    except Exception as e:
        return f"Error calling Gemini: {e}"

# wrapper to call from UI
def answer_from_report_or_gemini(user_query, df_report):
    # if df_report changed, rebuild index
    if ("last_index_build_df_shape" not in st.session_state) or (st.session_state.get("last_index_build_df_shape") != (df_report.shape if df_report is not None else (0,0))):
        build_faiss_index(df_report)
    return rag_generate_response(user_query, df_report, top_k=TOP_K)

# ----------------- End RAG / Vector DB -----------------

if page == "Research based First Draft":
    # Pharma Society Q&A Generator Section
    st.markdown('<div class="main-header">🤖 Research based First Draft </div>', unsafe_allow_html=True)
    st.write("🔬 This Q&A generator allows users to fetch answers to predefined queries about pharmaceutical societies by entering the society name in the text box. It uses OpenAI to generate answers specific to the entered society and displays them in a tabular format. Users can download this report as an Excel file or as a CSV file. It updates the data automatically every Monday at 10 AM IST.")
    
    # Define all available society options
    all_societies = [
        "FLASCO (Florida Society of Clinical Oncology)", 
        "GASCO (Georgia Society of Clinical Oncology)",
        "PSOH (Pennsylvania Society of Oncology and Hematology)",
        "WVOS (West Virginia Oncology Society)",
        "DSCO (Delaware Society of Clinical Oncology)",
        "OSNJ (Oncology Society of New Jersey)",
        "ESHOS (Empire State Hematology Oncology Society)"
    ]

    # Define all available society options
    new_societies = [
        "",
        "FLASCO (Florida Society of Clinical Oncology)", 
        "GASCO (Georgia Society of Clinical Oncology)",
        "PSOH (Pennsylvania Society of Oncology and Hematology)",
        "WVOS (West Virginia Oncology Society)",
        "DSCO (Delaware Society of Clinical Oncology)",
        "OSNJ (Oncology Society of New Jersey)",
        "ESHOS (Empire State Hematology Oncology Society)"
    ]
    
    # Define questions
    questions = [
        "What is the membership count for society_name? Respond with one word (number) only. That should just be an integer nothing like approx or members just a number.",
        "Does society_name encompasses community sites? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
        "Is society_name influential on state or local policy? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
        "Does society_name provide engagement opportunity with leadership? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
        "Does society_name provide support for clinical trial recruitment? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
        "Does society_name provide engagement opportunity with payors? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
        "Does society_name include area experts on its board? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
        "Is society_name involved in therapeutic research collaborations? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
        "Does society_name include top therapeutic area experts on its board? Respond with one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
        "Name the Region where the society_name is from? Just name the Region in word for the answer."
    ]
    
    GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")  # Add your GitHub token in the .env file
    GITHUB_REPO = "kushagraaery/USMApocbot"  # Replace with your GitHub repo
    FILE_PATH = "Pharma_Society_Report.xlsx"  # Path to the Excel file in the repo
    
    # GitHub API URL
    BASE_URL = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{FILE_PATH}"
    
    # Helper function to fetch Excel file from GitHub
    def fetch_excel_from_github():
        headers = {"Authorization": f"Bearer {GITHUB_TOKEN}"}
        response = requests.get(BASE_URL, headers=headers)
        if response.status_code == 200:
            content = response.json()
            file_data = base64.b64decode(content["content"])
            df = pd.read_excel(BytesIO(file_data))
            sha = content["sha"]  # Required for updating the file
            return df, sha
        else:
            st.error("Failed to fetch the Excel file from GitHub.")
            return None, None
    
    # Load data from GitHub
    existing_data, sha = fetch_excel_from_github()
    if existing_data is None:
        existing_data = pd.DataFrame()
    
    # Initialize session state to track dropdown options
    if "available_societies" not in st.session_state:
        st.session_state.available_societies = new_societies.copy()
    
    if "report_data" not in st.session_state:
        st.session_state.report_data = pd.DataFrame(columns=existing_data.columns if not existing_data.empty else ["Society Name"])
    
    # Dropdown menu to select a society
    selected_society = st.selectbox("Select a Society", st.session_state.available_societies, key="dropdown")
    
    # Column aliases
    def alias_columns(df):
        column_aliases = {
            "Society Name": "Society Name",
            "What is the membership count for society_name? Respond with one word (number) only. That should just be an integer nothing like approx or members just a number.": "Membership Count",
            "Does society_name encompasses community sites? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.": "Community Sites",
            "Is society_name influential on state or local policy? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.": "Policy Influence",
            "Does society_name provide engagement opportunity with leadership? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.": "Leadership Engagement",
            "Does society_name provide support for clinical trial recruitment? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.": "Clinical Trial Support",
            "Does society_name provide engagement opportunity with payors? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.": "Payor Engagement",
            "Does society_name include area experts on its board? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.": "Board Experts",
            "Is society_name involved in therapeutic research collaborations? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.": "Therapeutic Research",
            "Does society_name include top therapeutic area experts on its board? Respond with one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.": "Top Experts",
            "Name the Region where the society_name is from? Just name the Region in word for the answer.": "Region"
        }
        return df.rename(columns=column_aliases)
    
    # Function to fetch and display data for the selected society
    def display_selected_society(selected):
        if selected:  # Ensure a valid society is selected
            # Check if the selected society is already in the GitHub file
            if existing_data is not None and not existing_data.empty:
                # Filter data for the selected society
                society_data = existing_data[existing_data["Society Name"] == selected]
                
                if not society_data.empty:
                    # Check if the society data is already in the report
                    if "report_data" not in st.session_state:
                        st.session_state.report_data = pd.DataFrame()  # Initialize report_data if not already done
                    
                    # Filter out duplicates before appending
                    is_duplicate = st.session_state.report_data["Society Name"].isin(society_data["Society Name"]).any()
                    if not is_duplicate:
                        st.session_state.report_data = pd.concat([st.session_state.report_data, society_data], ignore_index=True)
                        st.success(f"Data for {selected} appended to the report.")
                        # Rebuild FAISS index for RAG after appending
                        try:
                            build_faiss_index(st.session_state.report_data)
                        except Exception as e:
                            st.warning(f"Could not build index right now: {e}")
                        # st.session_state.available_societies.remove(selected) # Remove the selected society from the dropdown options
                    else:
                        st.info(f"Data for {selected} is already in the report.")
                    
                    # Apply column aliasing and display the report
                    aliased_data = alias_columns(st.session_state.report_data)  # Apply column aliasing
                    st.dataframe(aliased_data)
                else:
                    st.warning(f"No existing data found for {selected}.")
            else:
                st.error("No existing data available to fetch from.")
    
    # Trigger the display of the selected society
    display_selected_society(selected_society)
    
    # Helper function to update Excel file in GitHub
    def update_excel_in_github(df, sha):
        headers = {"Authorization": f"Bearer {GITHUB_TOKEN}"}
        # Convert DataFrame to binary Excel content
        output = BytesIO()
        with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
            df.to_excel(writer, index=False)
        file_content = output.getvalue()
        # Prepare API payload
        payload = {
            "message": "Updated Excel file via Streamlit",
            "content": base64.b64encode(file_content).decode("utf-8"),
            "sha": sha
        }
        response = requests.put(BASE_URL, headers=headers, data=json.dumps(payload))
        if response.status_code == 200:
            st.success("Data updated successfully!")
        else:
            st.error(f"Failed to update the data: {response.text}")
    
    # Function to convert dataframe to Excel
    def convert_df_to_excel(df):
        output = BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            df.to_excel(writer, index=False, sheet_name='Sheet1')
        processed_data = output.getvalue()
        return processed_data
    
    # Button to fetch the existing Excel file
    if st.button("View Data"):
        df, sha = fetch_excel_from_github()
        if df is not None:
            aliased_df = alias_columns(df)
            st.success("Data fetched successfully!")
            st.write("Current data with aliased columns:")
            st.dataframe(aliased_df)
    
            # Add download button for the Excel file
            excel_data = convert_df_to_excel(aliased_df)
            st.download_button(
                label="Download as Excel",
                data=excel_data,
                file_name="data.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
            # If user fetches current data as report_data, update the RAG index too
            try:
                st.session_state.report_data = df
                build_faiss_index(st.session_state.report_data)
            except Exception:
                pass
    
    def send_email(smtp_server, smtp_port, sender_email, sender_password, receiver_email, subject, html_content):
        # Create the email message
        msg = MIMEMultipart()
        msg["From"] = sender_email
        msg["To"] = receiver_email
        msg["Subject"] = subject
        msg.attach(MIMEText(html_content, "html"))
    
        # Choose whether to use SSL or TLS
        try:
            if smtp_port == 465:  # Use SSL
                with smtplib.SMTP_SSL(smtp_server, smtp_port) as server:
                    server.login(sender_email, sender_password)
                    server.send_message(msg)
            elif smtp_port == 587:  # Use TLS
                with smtplib.SMTP(smtp_server, smtp_port) as server:
                    server.starttls()  # Secure the connection
                    server.login(sender_email, sender_password)
                    server.send_message(msg)
            return "Email sent successfully!"
        except Exception as e:
            return f"Failed to send email: {e}"
    
    # HTML Table Conversion (for email body)
    def dataframe_to_html(df):
        return df.to_html(index=False, border=1, classes="dataframe", justify="center")
    
    # Collect email details from user input
    receiver_email = "chouran1@gene.com"
    email_subject = "Consolidated Pharma Society Report"
    
    # Set Gmail SMTP server settings
    smtp_server = "smtp.gmail.com"  # Gmail SMTP server
    smtp_port = 587  # Choose SSL or TLS
    
    # Set your sender email here (e.g., your Gmail)
    sender_email = "johnwickcrayons@gmail.com"
    sender_password = "afpt eoyt asaq qzjh"
    
    # Send email if button clicked
    if st.button("Send Data to Google Sheets"):
        if receiver_email and email_subject and sender_email and sender_password:
            df = st.session_state.report_data
            html_table = dataframe_to_html(df)
            email_body = f"""
            <html>
            <head>
                <style>
                    .dataframe {{
                        font-family: Arial, sans-serif;
                        border-collapse: collapse;
                        width: 100%;
                    }}
                    .dataframe td, .dataframe th {{
                        border: 1px solid #ddd;
                        padding: 8px;
                    }}
                    .dataframe tr:nth-child(even) {{
                        background-color: #f2f2f2;
                    }}
                    .dataframe th {{
                        padding-top: 12px;
                        padding-bottom: 12px;
                        text-align: left;
                        background-color: #4CAF50;
                        color: white;
                    }}
                </style>
            </head>
            <body>
                <p>Dear Recipient,</p>
                <p>Find the attached consolidated report below:</p>
                {html_table}
                <p>Best regards,<br>Pharma Society Insights Team</p>
            </body>
            </html>
            """
            status = send_email(smtp_server, smtp_port, sender_email, sender_password, receiver_email, email_subject, email_body)
            # Display success or error message
            if "successfully" in status:
                st.success("Successfully sent data to Google Sheets!")
                # Show spinner for 10 seconds
                with st.spinner("Wait for a few seconds for the data to update..."):
                    time.sleep(10)
            else:
                st.error("Error while sending data to Google Sheets!")
    st.page_link("https://sites.google.com/gene.com/usma-poc/home", label="Navigate to Reviewer Page", icon="📝")
    
elif page == "Querying Engine":    
        com.iframe("https://lottie.host/embed/cab54264-ba4f-4663-8415-9992125e6d0a/dQgwO9lDGf.lottie")
        
        # Chatbot 2.0 Section with Enhanced Styling and Animations
        st.markdown("📋 This chatbot uses Gemini and the **consolidated report** data to answer your queries (RAG + Vector DB).")
        
        # Custom CSS for chatbot styling and animations
        st.markdown("""
            <style>
                .chat-container {
                    border: 2px solid #007bff;
                    border-radius: 10px;
                    padding: 15px;
                    background-color: #f8f9fa;
                    margin-bottom: 20px;
                }
                .chat-container h3 {
                    color: #007bff;
                    margin-bottom: 10px;
                }
                .user-message, .assistant-message {
                    display: flex;
                    align-items: flex-start;
                    margin-bottom: 15px;
                }
                .user-message {
                    animation: slideInRight 0.5s;
                }
                .assistant-message {
                    animation: slideInLeft 0.5s;
                }
                .chat-avatar {
                    width: 40px;
                    height: 40px;
                    border-radius: 50%;
                    margin-right: 10px;
                    background-size: cover;
                }
                .user-avatar {
                    background-image: url('https://via.placeholder.com/40/007bff/ffffff?text=U');
                }
                .assistant-avatar {
                    background-image: url('https://via.placeholder.com/40/28a745/ffffff?text=A');
                }
                .chat-bubble {
                    max-width: 75%;
                    padding: 10px 15px;
                    border-radius: 15px;
                    font-size: 0.95rem;
                    box-shadow: 0px 2px 4px rgba(0, 0, 0, 0.1);
                }
                .user-message .chat-bubble {
                    background-color: #007bff;
                    color: white;
                    border-top-left-radius: 0;
                }
                .assistant-message .chat-bubble {
                    background-color: #e9ecef;
                    color: #212529;
                    border-top-right-radius: 0;
                }
                .fadeIn {
                    animation: fadeIn 0.8s ease-in-out;
                }
                @keyframes slideInRight {
                    from { transform: translateX(100%); opacity: 0; }
                    to { transform: translateX(0); opacity: 1; }
                }
                @keyframes slideInLeft {
                    from { transform: translateX(-100%); opacity: 0; }
                    to { transform: translateX(0); opacity: 1; }
                }
                @keyframes fadeIn {
                    from { opacity: 0; }
                    to { opacity: 1; }
                }
            </style>
        """, unsafe_allow_html=True)
        
        # Initialize session state for Chatbot 2.0 messages
        if "messages_2" not in st.session_state:
            st.session_state["messages_2"] = [
                {"role": "assistant", "content": "I am here to answer questions based on your consolidated report. How can I help you?"}
            ]
        
        # Chatbot 2.0 input box
        chat_input_2 = st.chat_input("Ask a question about the consolidated report...")
        
        GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")  # Add your GitHub token in the .env file
        GITHUB_REPO = "kushagraaery/USMApocbot"  # Replace with your GitHub repo
        FILE_PATH = "Pharma_Society_Report.xlsx"  # Path to the Excel file in the repo
        
        # GitHub API URL
        BASE_URL = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{FILE_PATH}"

        # Helper function to fetch Excel file from GitHub
        def fetch_excel_from_github():
            headers = {"Authorization": f"Bearer {GITHUB_TOKEN}"}
            response = requests.get(BASE_URL, headers=headers)
            if response.status_code == 200:
                content = response.json()
                file_data = base64.b64decode(content["content"])
                df = pd.read_excel(BytesIO(file_data))
                sha = content["sha"]  # Required for updating the file
                return df, sha
            else:
                st.error("Failed to fetch the Excel file from GitHub.")
                return None, None

        # Format the report data as a context for OpenAI (kept for compatibility)
        def format_report_for_context(df):
            if df.empty:
                return "No report data is currently available."
            context = "Here is the consolidated report data:\n"
            for _, row in df.iterrows():
                context += f"Society Name: {row['Society Name']}\n"
                for col in df.columns[1:]:  # Skip 'Society Name'
                    context += f"  {col}: {row[col]}\n"
                context += "\n"
            return context.strip()
        
        # Note: original generate_gemini_response removed and replaced by RAG path below.
        
        # Predefined Prompt Buttons in a grid
        st.markdown('<div class="prompt-buttons">', unsafe_allow_html=True)
        cols = st.columns(3)
        
        with cols[0]:
            if st.button("List down all the societies inside the Report."):
                chat_input_2 = "List down all the societies inside the Report only if there is report data."
        with cols[1]:
            if st.button("Which Society do you think is the best out of all and why?"):
                chat_input_2 = "Which Society do you think is the best out of all and why only if there is report data?"
        with cols[2]:
            if st.button("Tell me the society names with highest and lowest count of membership."):
                chat_input_2 = "Tell me the society names with highest and lowest count of membership only if there is report data."
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Process Chatbot 2.0 input
        if chat_input_2:
            st.session_state["messages_2"].append({"role": "user", "content": chat_input_2})

            # Ensure report_data exists
            if "report_data" not in st.session_state:
                st.session_state.report_data = pd.DataFrame()
            df = st.session_state.report_data
        
            # Generate a response using RAG (FAISS + Gemini)
            with st.spinner("Generating RAG-based response..."):
                bot_reply_2 = answer_from_report_or_gemini(chat_input_2, df)
        
            st.session_state["messages_2"].append({"role": "assistant", "content": bot_reply_2})
        
        # Display Chatbot 2.0 conversation with new styling
        for msg in st.session_state["messages_2"]:
            if msg["role"] == "user":
                st.markdown(
                    f"""
                    <div class="user-message">
                        <div class="chat-avatar user-avatar"></div>
                        <div class="chat-bubble">{msg["content"]}</div>
                    </div>
                    """, unsafe_allow_html=True
                )
            elif msg["role"] == "assistant":
                st.markdown(
                    f"""
                    <div class="assistant-message">
                        <div class="chat-avatar assistant-avatar"></div>
                        <div class="chat-bubble">{msg["content"]}</div>
                    </div>
                    """, unsafe_allow_html=True
                )
        st.markdown('</div>', unsafe_allow_html=True)
        st.page_link("https://lookerstudio.google.com/reporting/1d479466-dbf2-4050-9f01-06b79437c30c/page/page_12345/edit", label="Link to Dashboard", icon="📊")

# Main chatbot page
elif page == "Pharma Insights Chatbot":

    # Chat response from Gemini (now wrapped to use RAG first)
    def get_gemini_response(prompt, df_report):
        # Use RAG first (report + Gemini), fall back to direct Gemini if no report data
        if df_report is not None and not df_report.empty:
            return answer_from_report_or_gemini(prompt, df_report)
        else:
            # no report data => plain Gemini
            try:
                model = genai.GenerativeModel('gemini-2.0-flash')
                response = model.generate_content(prompt)
                return response.text.strip()
            except Exception as e:
                return f"Error: {e}"

    st.markdown('<div class="main-header">💬 Pharma Insights Chatbot </div>', unsafe_allow_html=True)
    st.markdown('💡 This app features a chatbot powered by Gemini for answering society-related queries. When possible, answers are grounded in your consolidated report (RAG).', unsafe_allow_html=True)
    
    # Predefined Prompt Buttons
    st.markdown('<div class="prompt-buttons">', unsafe_allow_html=True)
    cols = st.columns(3)
    
    prompt = None
    
    with cols[0]:
        if st.button("What are the top 10 oncology societies in California actively supporting clinical trials and research initiatives?"):
            prompt = "What are the top 10 oncology societies in California actively supporting clinical trials and research initiatives?"
    with cols[1]:
        if st.button("Which Oncology Society in the World has the largest membership network and reach?"):
            prompt = "Which Oncology Society in the World has the largest membership network and reach?"
    with cols[2]:
        if st.button("Which Oncology Societies in California collaborate with pharmaceutical companies for drug development initiatives?"):
            prompt = "Which Oncology Societies in California collaborate with pharmaceutical companies for drug development initiatives?"

    cols = st.columns(3)
    with cols[0]:
        if st.button("List the Oncology Societies in California that offer leadership opportunities for healthcare professionals."):
            prompt = "List the Oncology Societies in California that offer leadership opportunities for healthcare professionals."
    with cols[1]:
        if st.button("Which Oncology Societies in California are most active in influencing state healthcare policies?"):
            prompt = "Which Oncology Societies in California are most active in influencing state healthcare policies?"
    with cols[2]:
        if st.button("Identify oncology societies in California that provide resources or support for community-based oncology practices."):
            prompt = "Identify oncology societies in California that provide resources or support for community-based oncology practices."
    st.markdown('</div>', unsafe_allow_html=True)

    # Chat input
    user_input = st.chat_input("Ask a question or select a prompt...")

    if "messages" not in st.session_state:
        st.session_state["messages"] = [{"role": "assistant", "content": "How can I assist you today?"}]
    
    if prompt or user_input:
        user_message = prompt if prompt else user_input
        st.session_state["messages"].append({"role": "user", "content": user_message})
        
        with st.spinner("Generating response..."):
            # Use RAG if report_data present
            df_report = st.session_state.get("report_data", pd.DataFrame())
            bot_reply = get_gemini_response(user_message, df_report)
            st.session_state["messages"].append({"role": "assistant", "content": bot_reply})
    
    # Show chat history
    for msg in st.session_state["messages"]:
        if msg["role"] == "user":
            st.chat_message("user").write(msg["content"])
        elif msg["role"] == "assistant":
            st.chat_message("assistant").write(msg["content"])

# Society lists and questions kept at bottom (duplicated for compatibility)
all_societies = [
    "FLASCO (Florida Society of Clinical Oncology)", 
    "GASCO (Georgia Society of Clinical Oncology)",
    "PSOH (Pennsylvania Society of Oncology and Hematology)",
    "WVOS (West Virginia Oncology Society)",
    "DSCO (Delaware Society of Clinical Oncology)",
    "OSNJ (Oncology Society of New Jersey)",
    "ESHOS (Empire State Hematology Oncology Society)"
]

new_societies = [""] + all_societies

questions = [
    "What is the membership count for society_name? Respond with one word (number) only. That should just be an integer nothing like approx or members just a number.",
    "Does society_name encompasses community sites? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
    "Is society_name influential on state or local policy? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
    "Does society_name provide engagement opportunity with leadership? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
    "Does society_name provide support for clinical trial recruitment? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
    "Does society_name provide engagement opportunity with payors? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
    "Does society_name include area experts on its board? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
    "Is society_name involved in therapeutic research collaborations? Respond one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
    "Does society_name include top therapeutic area experts on its board? Respond with one word ('yes' or 'no') only plus provide a justification for the answer also after a comma.",
    "Name the Region where the society_name is from? Just name the Region in word for the answer."
]
