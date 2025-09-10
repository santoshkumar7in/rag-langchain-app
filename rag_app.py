from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# Load document
loader = TextLoader("test.txt")
docs = loader.load()

# Create embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
vectorstore = FAISS.from_documents(docs, embeddings)

# Load a better model
model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Create HF pipeline
pipe = pipeline(
    "text2text-generation",
    model=model,
    tokenizer=tokenizer,
    max_length=200,
    truncation=True,
    device_map="auto"
)

llm = HuggingFacePipeline(pipeline=pipe)

# Custom prompt
prompt_template = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

{context}

Question: {question}
Answer:"""

PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

# Create QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(),
    chain_type_kwargs={"prompt": PROMPT}
)

def ask_question(question):
    result = qa_chain.invoke({"query": question})
    return result["result"]

if __name__ == "__main__":
    # Create test file if missing
    try:
        with open("test.txt", "r") as f:
            pass
    except FileNotFoundError:
        with open("test.txt", "w") as f:
            f.write("Tokyo is the capital of Japan. As of 2024, Tokyo has an estimated population of 37 million people.")

    question = input("Ask a question: ")
    answer = ask_question(question)
    print("\nAnswer:", answer)