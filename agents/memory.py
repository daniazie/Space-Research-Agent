from dataclasses import dataclass
from smolagents.models import ChatMessage, MessageRole
from smolagents.memory import MemoryStep
from typing import Any, Callable, Type, List, Dict, IO, Union
from io import BytesIO
import streamlit as st

@dataclass
class FileUploadStep(MemoryStep):
    task: str
    task_docs: Union[List[IO[bytes]], IO[bytes]] | None = None

    def to_messages(self, summary_mode = False) -> list[ChatMessage]:
        content = {'type': 'text', 'text': f'New task:\n{self.task}'}
        if self.task_docs:
            content.extend([{'type': 'files', 'document': doc} for doc in self.task_docs])
        
        return [ChatMessage(role=MessageRole.USER, content=content)]

