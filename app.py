import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
import os
import tempfile
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from htmlTempletes import css , user_template , bot_template
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.prompts import PromptTemplate

hf_key = os.getenv('HF_KEY')

def get_llm():
   
   llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Pro",
    task='text-generation',
    huggingfacehub_api_token=hf_key
    )
   model = ChatHuggingFace(llm=llm)
   return model


def get_pdf_text(pdf_docs):

    all_docs=[]
     # create temp file 
    for pdf in pdf_docs:
       with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
          temp_file.write(pdf.read())
          tmp_path = temp_file.name

       # load pdf using file path
       loader = PyPDFLoader(tmp_path)
       docs = loader.load()
       all_docs.extend(docs)

       # clean up    
       os.remove(tmp_path)

    return all_docs

def get_text_chunks(text):
   splitter = RecursiveCharacterTextSplitter(
      separators='\n',
      chunk_size = 1000,
      chunk_overlap = 200
   )
   chunks = splitter.split_documents(text)
   return chunks
@st.cache_resource    
def get_vectorstore(chunk_text):
   embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
  
   vectorstore = FAISS.from_documents(chunk_text,embedding=embeddings)
   return vectorstore

# def get_conversation_chain(vectorstore):
#    llm = get_llm()
# #    memory = ConversationBufferMemory(memory_key='chat_history', return_messages=True)
# #    conversation_chain = ConversationalRetrievalChain.from_llm(
# #       llm=llm,
# #       retriever = vectorstore.as_retriever()

# #    )
# #    return conversation_chain
def format_doc(retrieved_doc):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_doc)
  return context_text

def handleUserInput(user_question):
    response = st.session_state.conversation.invoke(user_question)
    answer = response.content
    
     # store history
    st.session_state.chat_history.append(("user", user_question))
    st.session_state.chat_history.append(("bot", answer))

    st.write(user_template.replace("{{MSG}}", user_question), unsafe_allow_html=True)
    st.write(bot_template.replace("{{MSG}}", answer), unsafe_allow_html=True)
   
   
def get_chain(vectorstore):

    llm = get_llm()

    # 1. retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 2. format docs function
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # 3. prompt (IMPORTANT FIXED VERSION)
    prompt = ChatPromptTemplate.from_template("""
        You are a precise and reliable assistant for answering questions based on provided context.

        RULES:
        1. Use ONLY the information present in the context below.
        2. Do NOT use outside knowledge or assumptions.
        3. If the answer is not fully supported by the context, respond exactly:
           "Sorry, I can't help you with this query."
        4. Be concise and direct. Avoid unnecessary explanation.
        5. If the context is partially relevant, only use the relevant parts.

        Context:
        {context}

        Question:
        {question}
        """)

    # 4. parallel step (this is correct)
    chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    return chain

def main():
    load_dotenv()
    st.set_page_config(page_title='Chat with Multiple PDFs', page_icon=':books:')
    st.write(css, unsafe_allow_html=True)


    if 'conversation' not in st.session_state:
       st.session_state.conversation = None
    
    
    if "chat_history" not in st.session_state:
       st.session_state.chat_history = []

 
    st.header('Chat with Multiple PDFs :books:')
    user_question =st.text_input('Ask a questions about your documents:')
    if user_question:
       handleUserInput(user_question)
    
    

    for role, msg in st.session_state.chat_history:
        if role == "user":
           st.write(user_template.replace("{{MSG}}", msg), unsafe_allow_html=True)
        else:
            st.write(bot_template.replace("{{MSG}}", msg), unsafe_allow_html=True)

    # st.write(user_template.replace("{{MSG}}", "Hello bot"), unsafe_allow_html=True)
    # st.write(bot_template.replace("{{MSG}}",'Hello Human' ), unsafe_allow_html=True)

    #sidebar
    with st.sidebar:
        st.subheader('Your documents')
        pdf_docs =  st.file_uploader(
            'Upload you PDFs here and click on Process', accept_multiple_files=True)  
        if st.button('Process'):
            with st.spinner('Processing...'):
              #get pdf text
              raw_text = get_pdf_text(pdf_docs)
            #   st.write(raw_text)

               # get the text chunk
              text_chunks = get_text_chunks(raw_text)


               # create the vector store
              vectorstore = get_vectorstore(text_chunks) 

              # conversation chain
              st.session_state.conversation = get_chain(vectorstore)

            st.success("✅ PDFs processed successfully! You can now ask questions.")




if __name__ =='__main__':
    main()
