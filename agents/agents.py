from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from smolagents import CodeAgent, ToolCallingAgent, WikipediaSearchTool, WebSearchTool, VisitWebpageTool, TransformersModel, PlanningStep
from transformers import BitsAndBytesConfig
from enum import verify
import torch
import gc


from agents.tools import ResearchDBRetrieverTool, TextbookRetrieverTool, LIDTool, TranslatorTool, LitUploaderTool, InMemoryRetrieverTool

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

def init_retriever_agent(model):
    research_retriever_tool = ResearchDBRetrieverTool()
    textbook_retriever_tool = TextbookRetrieverTool()
    inmemory_retriever_tool = InMemoryRetrieverTool()

    retriever_agent = ToolCallingAgent(
        tools=[research_retriever_tool, textbook_retriever_tool, inmemory_retriever_tool],
        model=model,
        max_steps=4,
        verbosity_level=2,
        name="document_retrieval",
        description="Fetches queries from research papers and textbooks."
    )
    return retriever_agent

def init_upload_agent(model):
    uploader_agent = ToolCallingAgent(
        tools=[LitUploaderTool],
        model=model,
        name='document_uploader',
        description="Uploads documents to vector database upon user's approval."
    )
    return uploader_agent

def init_web_agent(model):
    web_agent = ToolCallingAgent(
        tools=[
            WikipediaSearchTool(
                user_agent="get_space",
                language='en',
                content_type='summary',
                extract_format='WIKI'
            ),
            WebSearchTool(),
            VisitWebpageTool()
        ],
        model=model,
        name="web_search_agent",
        description="Runs web searches for you."
    )
    return web_agent

def init_translator_agent(model):
    lid_tool = LIDTool()
    translator_tool = TranslatorTool()

    translator_agent = ToolCallingAgent(
        tools=[lid_tool, translator_tool],
        model=model,
        name='translator_agent',
        description='identifies the language of a given text and translates it.'
    )
    
    return translator_agent
