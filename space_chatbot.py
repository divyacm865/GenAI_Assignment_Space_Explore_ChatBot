import gradio as gr
from dotenv import load_dotenv
import os

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain.chains import RetrievalQA

# LangSmith Tracing

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "space-chatbot"

#pdf
loader = PyPDFLoader("space_exploration.pdf")
documents = loader.load()

splitter = CharacterTextSplitter(
    chunk_size=120,
    chunk_overlap=15
)

chunks = splitter.split_documents(documents)

# Embeddings + Vector Store
embeddings = OllamaEmbeddings(model="granite-embedding:latest")

vectorstore = Chroma.from_documents(
    chunks,
    embeddings,
    collection_name="space_missions"
)

retriever = vectorstore.as_retriever()


# LLM 

llm = Ollama(model="llama3")


# Prompt Template

prompt_template = """
You are SpaceBot, a helpful assistant for answering questions about space missions and astronomy.

Use the following context to answer the question.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
"""

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=prompt_template
)

# Retrieval QA Chain

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": prompt}
)

# Chat History

chat_memory = InMemoryChatMessageHistory()

# Define chatbot interface
def chatbot_interface(user_input, history):
    response = qa_chain.run(user_input)

    # Append messages in the correct format
    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": response})

    return history, ""  # Clear textbox

# Gradio 
with gr.Blocks() as demo:
    gr.Markdown(" Hello, I am SpaceBot \nAsk me about missions or astronomy!")

    chatbot = gr.Chatbot()
    msg = gr.Textbox(label="Ask a question")
    clear = gr.Button("Clear History")

    msg.submit(
        chatbot_interface,
        inputs=[msg, chatbot],
        outputs=[chatbot, msg]
    )

    clear.click(lambda: [], None, chatbot)


if __name__ == "__main__":
    demo.launch()
