# Projeto: Agente de Recuperação Aumentada por Geração (RAG) Local

Este repositório contém a implementação de um sistema RAG (Retrieval-Augmented Generation) desenvolvido como parte da trilha de Especialização em Inteligência Artificial. O projeto foca na implementação de arquiteturas de IA que priorizam a privacidade e o processamento local.

## Objetivo
O sistema permite a consulta inteligente a documentos de texto proprietários (.txt). Ele utiliza técnicas de busca semântica para extrair informações relevantes de uma base de conhecimento local e as fornece a um modelo de linguagem (LLM) para geração de respostas precisas e contextualizadas.



## Tecnologias e Frameworks
- Linguagem: Python 3.10+
- Orquestração: LangChain (v1.x)
- Interface de Cadeia: LangChain Expression Language (LCEL)
- Banco de Dados Vetorial: ChromaDB
- Servidor de Inferência: LM Studio (API local compatível com OpenAI)
- Modelos Utilizados: 
  - LLM: Gemma-3-1b-it
  - Embeddings: Embedding-gemma-300m-qat

## Arquitetura Técnica

### 1. Processamento de Dados (ETL)
O documento base.txt é carregado e processado pelo RecursiveCharacterTextSplitter. A divisão é configurada com chunk_size=500 e chunk_overlap=50, garantindo que o contexto não seja perdido entre as quebras de bloco.

### 2. Vetorização e Recuperação
Os blocos de texto são convertidos em vetores densos através do modelo de embeddings do Google (Gemma) via LM Studio. Esses vetores são armazenados no ChromaDB, permitindo buscas por similaridade de cosseno durante as consultas.

### 3. Orquestração com LCEL
A cadeia de execução foi construída utilizando a nova sintaxe declarativa do LangChain (LCEL). Isso permite um fluxo de dados mais transparente e modular:
- O input do usuário é enviado ao Retriever.
- O contexto recuperado é formatado e injetado no Prompt Template.
- O LLM processa o prompt e o output é tratado pelo StrOutputParser.



## Requisitos de Execução

### Configuração do LM Studio
- Servidor local ativo em: http://127.0.0.1:1234
- Modelo Gemma-3-1b-it carregado.
- Modelo Embedding-gemma-300m-qat configurado para o endpoint de embeddings.

### Instalação
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install langchain langchain-community langchain-openai chromadb