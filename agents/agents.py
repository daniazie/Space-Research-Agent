from smolagents import CodeAgent, ToolCallingAgent, WikipediaSearchTool, WebSearchTool, VisitWebpageTool, LiteLLMModel, PlanningStep
from agents.tools import ResearchDBRetrieverTool, LIDTool, TranslatorTool, LitUploaderTool, InMemoryRetrieverTool, WriterTool
from agents.structure_output import FinalAnswer

import jsonref
import json


def get_schema():
        schema = FinalAnswer.model_json_schema(mode='validation')
        schema = jsonref.replace_refs(schema, jsonschema=True)
        print(schema, flush=True)
        del schema['$defs']
        print(schema, flush=True)
        json_schema = {
            'type': 'json_schema',
            'json_schema': {
                'schema': schema
            }
        }

        return json.dumps(json_schema, indent=2)


def init_retriever_agent(model):
    research_retriever_tool = ResearchDBRetrieverTool()
    inmemory_retriever_tool = InMemoryRetrieverTool()

    retriever_agent = ToolCallingAgent(
        tools=[research_retriever_tool, inmemory_retriever_tool],
        model=model,
        max_steps=4,
        name="document_retrieval",
        description="Fetches queries from research papers and textbooks.",
        verbosity_level=1,
    )
    return retriever_agent

def init_upload_agent(model):
    uploader_agent = ToolCallingAgent(
        tools=[LitUploaderTool()],
        model=model,
        name='document_uploader',
        description="Uploads documents to vector database upon user's approval.",
        verbosity_level=1,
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
        description="Runs web searches for you.",
        verbosity_level=1,
    )
    return web_agent

def init_translator_agent(model):
    lid_tool = LIDTool()
    translator_tool = TranslatorTool()

    translator_agent = ToolCallingAgent(
        tools=[lid_tool, translator_tool],
        model=model,
        name='translator_agent',
        description='Identifies the language of a given text and translates it.',
        verbosity_level=1,
    )
    
    return translator_agent

def init_reporter_agent(model):
    reporter_tool = WriterTool()

    reporter_agent = ToolCallingAgent(
        tools=[reporter_tool],
        model=model,
        name='writer_agent',
        description="Writes a comprehensive report based on the JSON dict results of a query for human accessability.",
        verbosity_level=1,
    )
    return reporter_agent