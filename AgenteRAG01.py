import os
# 1. Carregamento e Processamento
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# 2. Modelos (LM Studio emula a API da OpenAI)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# 3. Estrutura LCEL (Substitui create_retrieval_chain)
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# --- CONFIGURAÇÕES ---
CAMINHO_TXT = "/home/manasses/AgentesIA/Alura/Projeto1/base.txt"
URL_LM_STUDIO = "http://127.0.0.1:1234/v1"

def executar_projeto():
    # A. CARREGAR DOCUMENTO
    if not os.path.exists(CAMINHO_TXT):
        print(f"❌ Erro: Arquivo não encontrado em {CAMINHO_TXT}")
        return

    loader = TextLoader(CAMINHO_TXT, encoding='utf-8')
    docs = loader.load()

    # B. DIVIDIR TEXTO (CHUNKS)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    # C. EMBEDDINGS E VECTOR STORE
    # Nota: O LM Studio deve estar com o modelo carregado e o servidor ON
    embeddings = OpenAIEmbeddings(
        base_url=URL_LM_STUDIO, 
        api_key="lm-studio",
        model="text-embedding-embeddinggemma-300m-qat",
        check_embedding_ctx_length=False
    )
    
    print("Otimizando base de conhecimento (Vector Store)...")
    vectorstore = Chroma.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # D. CONFIGURAR LLM (Gemma 3 via LM Studio)
    llm = ChatOpenAI(
        base_url=URL_LM_STUDIO,
        api_key="lm-studio",
        model="gemma-3-1b-it",
        temperature=0.1
    )

    # E. DEFINIR PROMPT MODERNO
    template = """
    Você é um assistente especializado. Use estritamente o contexto abaixo para responder.
    Se a resposta não estiver no texto, diga apenas que não tem informações suficientes.

    CONTEXTO:
    {context}

    PERGUNTA: 
    {question}

    RESPOSTA:
    """
    prompt = ChatPromptTemplate.from_template(template)

    # F. MONTAGEM DA CADEIA (LCEL - O "Pulo do Gato")
    # Este pipe resolve os erros de importação que você teve
    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # G. EXECUÇÃO
    print("\n" + "="*30)
    pergunta = "Qual o tema principal tratado no documento base.txt?"
    print(f"🤖 Pergunta: {pergunta}")
    
    try:
        print("Aguardando resposta do Gemma 3 local...")
        resposta = rag_chain.invoke(pergunta)
        print(f"\n✅ RESPOSTA:\n{resposta}")
    except Exception as e:
        print(f"\n❌ Erro ao processar: {e}")
        print("Verifique se o LM Studio está com o servidor ativo na porta 1234.")

if __name__ == "__main__":
    executar_projeto()