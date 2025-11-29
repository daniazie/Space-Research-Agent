from pydantic import BaseModel, Field
from typing import List, Dict, TypedDict

class ExplainInfo(BaseModel):
    key_point: str = Field(description="Key point(s) of a given source that is most relevant to the user's query.")
    explanation: str = Field(description="Further explanation of key points (e.g. reasons, methods, definitions, etc.)")
    sources: str = Field(description="Sources (links, citations, etc.)")

class FromSearch(BaseModel):
    item: str = Field(description="List entry (Keyword / Key phrase).")
    info: List[ExplainInfo] = Field(description="Describes listed entry.")
    relevance: str = Field(description="Reason why the item was deemed relevant (e.g. relevance to topic, similarities to user's idea / proposed methodology, suggestions for idea implementations, etc.)")

class FromResearch(BaseModel):
    metadata: str = Field(description="Paper title, author(s), publication date, venue / journal.")
    overview: str = Field(description="An overview of the paper.")
    relevance: str = Field(description="Reason why the retrieved paper was thought to be relevant.")

class FinalAnswer(BaseModel):
    brief: str = Field(description="An overview of the overall answer.")
    information: List[FromSearch] = Field(description="List of general findings.")
    relevant_research: List[FromResearch] = Field(description="List of findings based on research papers.")
    additional_explanations: str = Field(description="Further details and/or explanations relevant to information retrieved.")
    wrapup: str = Field(description="A short summary of the final answer.")