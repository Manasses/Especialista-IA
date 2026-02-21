import os
# Trocamos o PyPDFLoader pelo TextLoader
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI


# Imports das cadeias modernas (que estavam dando erro no VS Code)
from langchain_core.prompts import ChatPromptTemplate

# Configuração do caminho do arquivo TXT
CAMINHO_TXT = "/home/manasses/AgentesIA/Alura/Projeto1/base.txt"

# Carregando o arquivo de texto
# O encoding='utf-8' é importante no Linux para evitar erros com acentuação
loader = TextLoader(CAMINHO_TXT, encoding='utf-8')
documents = loader.load()

print(f"Documento carregado com sucesso! Tamanho do texto: {len(documents[0].page_content)} caracteres.")