"""Graph schema module."""

from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Any


class NodeType(Enum):
    """Graph node types."""
    PERSON = "Person"
    ORGANIZATION = "Organization"
    TECHNOLOGY = "Technology"
    FRAMEWORK = "Framework"
    DATABASE = "Database"
    CONCEPT = "Concept"
    LOCATION = "Location"
    DATE = "Date"
    ENTITY = "Entity"


class EdgeType(Enum):
    """Graph edge types."""
    CREATED_BY = "CREATED_BY"
    DEVELOPED_BY = "DEVELOPED_BY"
    FOUNDED_BY = "FOUNDED_BY"
    USES = "USES"
    INTEGRATES_WITH = "INTEGRATES_WITH"
    PART_OF = "PART_OF"
    BASED_ON = "BASED_ON"
    RELEASED_IN = "RELEASED_IN"
    LOCATED_IN = "LOCATED_IN"
    RELATED_TO = "RELATED_TO"


@dataclass
class NodeSchema:
    """Node schema definition."""
    label: str
    required_properties: List[str] = field(default_factory=lambda: ["name"])
    optional_properties: List[str] = field(default_factory=list)
    indexes: List[str] = field(default_factory=lambda: ["name"])

    def to_cypher_constraint(self) -> str:
        return f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{self.label}) REQUIRE n.name IS UNIQUE"

    def to_cypher_index(self, prop: str) -> str:
        return f"CREATE INDEX IF NOT EXISTS FOR (n:{self.label}) ON (n.{prop})"


@dataclass
class EdgeSchema:
    """Edge schema definition."""
    type: str
    source_labels: List[str] = field(default_factory=list)
    target_labels: List[str] = field(default_factory=list)
    properties: List[str] = field(default_factory=list)


class GraphSchema:
    """
    Knowledge Graph schema manager.

    Defines and validates node and edge schemas.
    """

    def __init__(self):
        self.node_schemas: Dict[str, NodeSchema] = {}
        self.edge_schemas: Dict[str, EdgeSchema] = {}
        self._init_default_schema()

    def _init_default_schema(self):
        """Initializes default schema."""
        nodes = [
            NodeSchema("Person", ["name"], ["birth_date", "nationality"]),
            NodeSchema("Organization", ["name"], ["founded_date", "industry"]),
            NodeSchema("Technology", ["name"], ["version", "release_date"]),
            NodeSchema("Framework", ["name"], ["language", "license"]),
            NodeSchema("Database", ["name"], ["type"]),
            NodeSchema("Concept", ["name"], ["definition"]),
            NodeSchema("Location", ["name"], ["country"]),
            NodeSchema("Date", ["name"], ["year"]),
            NodeSchema("Entity", ["name"], ["description"]),
        ]

        edges = [
            EdgeSchema("CREATED_BY", ["Technology", "Framework"], [
                       "Person", "Organization"]),
            EdgeSchema("USES", ["Technology", "Framework"],
                       ["Technology", "Framework"]),
            EdgeSchema("INTEGRATES_WITH", ["Technology"], ["Technology"]),
            EdgeSchema("PART_OF", ["Entity"], ["Entity"]),
            EdgeSchema("BASED_ON", ["Technology"], ["Technology", "Concept"]),
            EdgeSchema("RELEASED_IN", ["Technology"], ["Date"]),
            EdgeSchema("LOCATED_IN", ["Organization"], ["Location"]),
        ]

        for n in nodes:
            self.add_node_schema(n)
        for e in edges:
            self.add_edge_schema(e)

    def add_node_schema(self, schema: NodeSchema):
        self.node_schemas[schema.label] = schema

    def add_edge_schema(self, schema: EdgeSchema):
        self.edge_schemas[schema.type] = schema

    def get_node_labels(self) -> List[str]:
        return list(self.node_schemas.keys())

    def get_edge_types(self) -> List[str]:
        return list(self.edge_schemas.keys())

    def get_all_constraints(self) -> List[str]:
        return [s.to_cypher_constraint() for s in self.node_schemas.values()]

    def validate_node(self, label: str, properties: Dict[str, Any]) -> bool:
        if label not in self.node_schemas:
            return False

        schema = self.node_schemas[label]
        return all(p in properties for p in schema.required_properties)
