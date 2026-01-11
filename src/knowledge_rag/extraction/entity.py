"""Entity extraction module."""

from enum import Enum
from dataclasses import dataclass, field
from typing import List, Optional
import json
import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from knowledge_rag.core.llm import create_llm
from knowledge_rag.core.exceptions import ExtractionError


class EntityType(Enum):
    """Entity types."""
    PERSON = "person"
    ORGANIZATION = "organization"
    TECHNOLOGY = "technology"
    CONCEPT = "concept"
    PRODUCT = "product"
    LOCATION = "location"
    DATE = "date"
    EVENT = "event"
    OTHER = "other"


@dataclass
class Entity:
    """Extracted entity."""
    name: str
    type: EntityType
    description: Optional[str] = None
    aliases: List[str] = field(default_factory=list)
    confidence: float = 1.0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "type": self.type.value,
            "description": self.description,
            "aliases": self.aliases,
            "confidence": self.confidence,
        }


class EntityExtractor:
    """
    Extracts entities from text using LLM.

    Attributes:
        model: Ollama model name
    """

    EXTRACTION_PROMPT = """You are an entity extraction expert.
Extract all important entities from the following text.

For each entity, determine:
- name: Entity name
- type: person, organization, technology, concept, product, location, date, event, other
- description: Brief description

Text:
{text}

Respond in JSON format:
[{{"name": "...", "type": "...", "description": "..."}}]

Entities:"""

    def __init__(self, model: Optional[str] = None):
        self.model = model
        self._llm = None

    @property
    def llm(self):
        """Lazy loading LLM."""
        if self._llm is None:
            self._llm = create_llm(model=self.model, temperature=0.1)
        return self._llm

    def extract(self, text: str) -> List[Entity]:
        """
        Extracts entities from text.

        Args:
            text: Text to process

        Returns:
            List[Entity]: Extracted entities
        """
        if not text or not text.strip():
            return []

        prompt = ChatPromptTemplate.from_template(self.EXTRACTION_PROMPT)
        chain = prompt | self.llm | StrOutputParser()

        try:
            result = chain.invoke({"text": text})
            return self._parse_response(result)
        except Exception as e:
            raise ExtractionError(f"Entity extraction error: {e}")

    def _parse_response(self, response: str) -> List[Entity]:
        """Parses LLM response."""
        try:
            if "<think>" in response:
                response = response.split("</think>")[-1]

            match = re.search(r'\[.*?\]', response, re.DOTALL)
            if match:
                data = json.loads(match.group())

                entities = []
                for item in data:
                    try:
                        entity = Entity(
                            name=item.get("name", ""),
                            type=EntityType(item.get("type", "other").lower()),
                            description=item.get("description"),
                        )
                        if entity.name:
                            entities.append(entity)
                    except (ValueError, KeyError):
                        continue

                return entities
        except json.JSONDecodeError:
            pass

        return []
