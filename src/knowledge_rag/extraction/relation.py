"""Relation extraction module."""

from enum import Enum
from dataclasses import dataclass
from typing import List, Optional, Tuple
import json
import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from knowledge_rag.core.llm import create_llm
from knowledge_rag.core.exceptions import ExtractionError
from .entity import Entity, EntityType


class RelationType(Enum):
    """Relation types."""
    CREATED_BY = "created_by"
    DEVELOPED_BY = "developed_by"
    FOUNDED_BY = "founded_by"
    USES = "uses"
    INTEGRATES_WITH = "integrates_with"
    PART_OF = "part_of"
    BASED_ON = "based_on"
    RELEASED_IN = "released_in"
    LOCATED_IN = "located_in"
    RELATED_TO = "related_to"


@dataclass
class Relation:
    """Relation between two entities."""
    source: str
    target: str
    relation_type: RelationType
    description: Optional[str] = None
    confidence: float = 1.0

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "target": self.target,
            "relation_type": self.relation_type.value,
            "description": self.description,
            "confidence": self.confidence,
        }

    def __str__(self) -> str:
        return f"({self.source}) --[{self.relation_type.value}]--> ({self.target})"


@dataclass
class Triple:
    """Knowledge Graph triple: (Subject, Predicate, Object)."""
    subject: str
    predicate: str
    object: str
    subject_type: Optional[EntityType] = None
    object_type: Optional[EntityType] = None
    confidence: float = 1.0

    def to_tuple(self) -> Tuple[str, str, str]:
        return (self.subject, self.predicate, self.object)

    def to_dict(self) -> dict:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "subject_type": self.subject_type.value if self.subject_type else None,
            "object_type": self.object_type.value if self.object_type else None,
        }

    def to_cypher(self) -> str:
        """Generates Neo4j Cypher CREATE statement."""
        s_label = self.subject_type.value.title() if self.subject_type else "Entity"
        o_label = self.object_type.value.title() if self.object_type else "Entity"
        predicate = self.predicate.upper().replace(" ", "_")

        return f'MERGE (s:{s_label} {{name: "{self.subject}"}}) MERGE (o:{o_label} {{name: "{self.object}"}}) MERGE (s)-[:{predicate}]->(o)'

    def __str__(self) -> str:
        return f"({self.subject}) --[{self.predicate}]--> ({self.object})"


class RelationExtractor:
    """
    Extracts relations between entities using LLM.

    Attributes:
        model: Ollama model name
    """

    EXTRACTION_PROMPT = """You are a relation extraction expert.
Given text and entities, extract relationships between them.

Text:
{text}

Entities: {entities}

Relation types: created_by, developed_by, founded_by, uses, integrates_with, part_of, based_on, released_in, located_in, related_to

Respond in JSON format:
[{{"source": "...", "relation_type": "...", "target": "..."}}]

Relations:"""

    def __init__(self, model: Optional[str] = None):
        self.model = model
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = create_llm(model=self.model, temperature=0.1)
        return self._llm

    def extract(
        self,
        text: str,
        entities: Optional[List[Entity]] = None,
    ) -> List[Relation]:
        """
        Extracts relations.

        Args:
            text: Text
            entities: Pre-extracted entities

        Returns:
            List[Relation]: Extracted relations
        """
        if not text or not text.strip():
            return []

        entity_str = ", ".join([e.name for e in entities]
                               ) if entities else "(automatic)"

        prompt = ChatPromptTemplate.from_template(self.EXTRACTION_PROMPT)
        chain = prompt | self.llm | StrOutputParser()

        try:
            result = chain.invoke({"text": text, "entities": entity_str})
            return self._parse_response(result)
        except Exception as e:
            raise ExtractionError(f"Relation extraction error: {e}")

    def _parse_response(self, response: str) -> List[Relation]:
        """Parses LLM response."""
        try:
            if "<think>" in response:
                response = response.split("</think>")[-1]

            match = re.search(r'\[.*?\]', response, re.DOTALL)
            if match:
                data = json.loads(match.group())

                relations = []
                for item in data:
                    try:
                        rel_type = RelationType(
                            item.get("relation_type", "related_to").lower())
                        relation = Relation(
                            source=item.get("source", ""),
                            target=item.get("target", ""),
                            relation_type=rel_type,
                        )
                        if relation.source and relation.target:
                            relations.append(relation)
                    except (ValueError, KeyError):
                        continue

                return relations
        except json.JSONDecodeError:
            pass

        return []

    def to_triples(
        self,
        relations: List[Relation],
        entity_map: Optional[dict] = None,
    ) -> List[Triple]:
        """Converts relations to triples."""
        triples = []

        for rel in relations:
            s_type = entity_map.get(rel.source.lower(
            )).type if entity_map and rel.source.lower() in entity_map else None
            o_type = entity_map.get(rel.target.lower(
            )).type if entity_map and rel.target.lower() in entity_map else None

            triples.append(Triple(
                subject=rel.source,
                predicate=rel.relation_type.value,
                object=rel.target,
                subject_type=s_type,
                object_type=o_type,
                confidence=rel.confidence,
            ))

        return triples
