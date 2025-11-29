from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from transformers import BitsAndBytesConfig, pipeline
from smolagents import CodeAgent, ToolCallingAgent, WikipediaSearchTool, WebSearchTool, VisitWebpageTool, Tool, tool, TransformersModel, MultiStepAgent
import fasttext
import faiss
from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_unstructured import UnstructuredLoader
from unstructured.cleaners.core import clean_extra_whitespace
from huggingface_hub import hf_hub_download
from typing_extensions import List, Union, Optional, IO
from io import StringIO
import torch
import gc

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

class InMemoryRetrieverTool(Tool):
    name = "inmemory_retriever"
    description = """Uses semantic search to retrieve research papers uploaded by the user that could be most relevant to answer the given query."""

    inputs = {
       "query": {
          "type": "string",
          "description": "The query to perform. This should be semantically close to the query. Use the affirmative form rather than a question.",
       }
    }

    output_type = "string"

    def __init__(self, docs: Union[List[IO[bytes]], IO[bytes]], **kwargs):
 
        self.loader = UnstructuredLoader(file=docs, post_processors=[clean_extra_whitespace], chunking_strategy='by_title', max_characters=1000000,)

        docs = self.loader.load()

        self.vector_store = InMemoryVectorStore(embeddings)
        self.vector_store.add_documents(docs)
        self.retriever = self.vector_store.as_retriever(search_type='mmr', k=10)

    def forward(self, query: str) -> str:
       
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
            persist_directory="space_agent/space_db",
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
    

class TextbookRetrieverTool(Tool):
    name = 'textbook_retriever'
    description = "Uses semantic search to retrieve parts of textbooks that could be most relevant to answer your query."

    inputs = {
        "query": {
            "type": "string",
            "description": "The query to perform. This should be semantically close to your target documents. Use the affirmative form rather than a question.",
        }
    }

    output_type = "string"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.retriever = Chroma(
            embedding_function=embeddings,
            persist_directory="space_agent/space_db",
            collection_name='textbooks'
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
       "document": {
          "type": "string",
          "description": "Document to be uploaded to vector database."
       }
    }

    output_schema = {
       "type": "string",
       "enum": ['Success', 'Failure']
    }

    output_type = "string"

    def __init__(self, docs: Union[List[IO[bytes]], IO[bytes]] | None = None, **kwargs):
        self.vector_store = Chroma(
            embedding_function=embeddings,
            persist_directory="space_agent/space_db",
            collection_name='literature'
       )

        self.loader = UnstructuredLoader(file=docs, post_processors=[clean_extra_whitespace], chunking_strategy='by_title', max_characters=1000000,)

    def forward(self, query: str = None) -> str:
        docs = []
        
        docs = self.loader.load()

        ids = list(map(lambda doc: self.vector_store.add_documents(doc), docs))

        if ids:
           return 'Success'
        else:
           return 'Failure'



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

        pipe = pipeline(
            'translation',
            model='ModelSpace/GemmaX2-28-2B-v0.1',
            #return_full_text=False,
            dtype=torch.bfloat16,
            max_length=2048,
            device_map='auto'
        )

        self.model = HuggingFacePipeline(pipeline=pipe)

        super().__init__(**kwargs)

    def forward(self, text: str, src_lang: str, tgt_lang: str) -> str:
        """Translate the given text."""

        assert isinstance(text, str), "Your search query must be a string."

        if src_lang == 'English':
          tgt_lang = 'Korean'
        else:
          tgt_lang = 'English'

        text = "Translate the following text from {} to {}: ".format(src_lang, tgt_lang) + text
        translation = self.model.invoke(text)

        return translation