from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from smolagents import CodeAgent, ToolCallingAgent, WikipediaSearchTool, WebSearchTool, VisitWebpageTool, Tool, tool, TransformersModel, MultiStepAgent
import fasttext
from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_unstructured import UnstructuredLoader
from unstructured.cleaners.core import clean_extra_whitespace
from huggingface_hub import hf_hub_download
from typing import IO, List, Union, Optional, Any
# from typing_extensions import List, Union, Optional, IO
from io import StringIO
import ollama
import torch
import gc

embeddings = OllamaEmbeddings(model='all-minilm:33m')

class InMemoryRetrieverTool(Tool):
    name = "inmemory_retriever"
    description = """Uses semantic search to retrieve research papers uploaded by the user that could be most relevant to answer the given query."""

    inputs = {
       "query": {
          "type": "string",
          "description": "The query to perform. This should be semantically close to the query. Use the affirmative form rather than a question.",
       },
       "documents": {
          "type": "any",
          "description": "Document to be uploaded to vector database."
       }
    }

    output_type = "string"

    def __init__(self, **kwargs):
        self.vector_store = InMemoryVectorStore(embeddings)

    def forward(self, query: str, documents: Any) -> str:
        if documents:
            self.loader = UnstructuredLoader(file=documents, post_processors=[clean_extra_whitespace], chunking_strategy='by_title', max_characters=2048,)

            docs = self.loader.load()
            
            self.vector_store.add_documents(docs)
            self.retriever = self.vector_store.as_retriever(search_type='mmr', k=10)

            outputs = self.retriever.invoke(query)

            return "\nRetrieved documents:\n" + "".join(
                    [
                        f"\n\n===== Document {str(i)} =====\n" + doc.page_content
                        for i, doc in enumerate(outputs)
                    ]
                )


class ResearchDBRetrieverTool(Tool):
    name = 'research_retriever'
    description = """Uses semantic search to retrieve research papers from a database that could be most relevant to answer the given query."""

    inputs = {
        "query": {
            "type": "string",
            "description": "The query to perform. This should be semantically close to the query. Use the affirmative form rather than a question.",
        }
    }

    output_type = "string"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.retriever = Chroma(
            embedding_function=embeddings,
            persist_directory="./space_db",
            collection_name='literature'
        ).as_retriever(search_type='mmr', k=10)

    def forward(self, query: str) -> str:
        """Execute the retrieval based on the provided query."""

        assert isinstance(query, str), "Your search query must be a string."

        docs = self.retriever.invoke(query)

        return "\nRetrieved documents:\n" + "".join(
            [
                f"\n\n===== Document {str(i)} =====\n" + doc.page_content
                for i, doc in enumerate(docs)
            ]
        )
    
class LitUploaderTool(Tool):
    name = "literature_uploader"
    description = "Uploads a file to the vector database"
    
    inputs = {
       "documents": {
          "type": "any",
          "description": "Document to be uploaded to vector database."
       }
    }

    output_schema = {
       "type": "string",
       "enum": ['Successfully stored {} file(s).', 'Saving failed.']
    }

    output_type = "string"

    def __init__(self, **kwargs):
        self.vector_store = Chroma(
            embedding_function=embeddings,
            persist_directory="./space_db",
            collection_name='literature'
       )

    def forward(self, documents: Any) -> str:
        if isinstance(documents, list):
            self.num_docs = len(documents)
        else:
            self.num_docs = 1        
        loader = UnstructuredLoader(file=documents, post_processors=[clean_extra_whitespace], chunking_strategy='by_title', max_characters=2048,)
        documents = []
        for chunk in loader.lazy_load():
            documents.append(chunk)

        self.ids = self.vector_store.add_documents(documents)
        if self.ids:
           return 'Successfully stored {} file(s).'.format(self.num_docs)
        else:
           return 'Saving failed.'



class LIDTool(Tool):
  name = "language_identifier"
  description = "identifies the language of a given text."

  inputs = {
      "text": {
          "type": "string",
          "description": "The text to identify the language of."
      }
  }

  output_schema = {
      "type": "string",
      "enum": ["English", "Korean"]
  }

  output_type = "string"

  def __init__(self, **kwargs):
    model_path = hf_hub_download("facebook/fasttext-language-identification", "model.bin")
    self.model = fasttext.load_model(model_path)
    self.lang_map = {'eng_Latn': 'English', 'kor_Hang': 'Korean'}
    super().__init__(**kwargs)

  def forward(self, text: str) -> str:
    """Identify the language of the provided text."""
    assert isinstance(text, str), "Your input must be a string."

    lang = self.model.predict(text, k=1)[0][0].split("__label__")[1]

    if lang in self.lang_map:
      return self.lang_map[lang]
    else:
      return lang
    
class TranslatorTool(Tool):
    name = 'translator'
    description = "Translate queries into English and translate the results of the queries back into English. Return only the translation, without explanation."

    inputs = {
        "text": {
            "type": "string",
            "description": "The text to translate.",
        },
        "src_lang": {
            "type": "string",
            "description": "The language of the text to translate.",
            "enum": ["English", "Korean"]
        },
        "tgt_lang": {
            "type": "string",
            "description": 'The language a text is to be translated into.',
            "enum": ['English', 'Korean']
        }
    }

    output_type = "string"

    def __init__(self, **kwargs):
        self.model = ChatOllama(model='gemma3:4b-cloud', base_url='https://ollama.com')
        super().__init__(**kwargs)

    def forward(self, text: str, src_lang: str, tgt_lang: str) -> str:
        """Translate the given text."""

        assert isinstance(text, str), "Your search query must be a string."

        if src_lang == 'English':
          tgt_lang = 'Korean'
        else:
          tgt_lang = 'English'

        prompt = "Translate the following text from {src} to {tgt}:\n{src}: {text}\n{tgt}: ".format(src=src_lang, text=text, tgt=tgt_lang)
        translation = self.model.invoke(prompt)

        return translation
    
class WriterTool(Tool):
    name = "writer_tool"
    description = "Converts JSON dictionary to human-readable report, formatted in Markdown."

    inputs = {
        "sys_prompt": {
           "type": "string",
           "description": "System prompt for report generation."
        },
        "query_results": {
            "type": "object",
            "description": "Dictionary to transform to Markdown."
        }
    }

    output_type = "string"

    def __init__(self, **kwargs):
        self.model = ChatOllama(model='gemma3:4b-cloud', base_url='https://ollama.com')
        super().__init__(**kwargs)

    def forward(self, sys_prompt: str, query_results: dict) -> str:
        """Transform dict to report"""

        prompt = ChatPromptTemplate.from_messages(
           [
              ("system", sys_prompt),
              ("human", "{}")
           ]
        )

        query = str(query_results)

        chain = prompt | self.model

        report = chain.invoke(query)
        return report