"""Graph manager module."""

from typing import List, Optional, Dict, Any
from contextlib import contextmanager

from knowledge_rag.config import get_settings
from knowledge_rag.core.exceptions import GraphError
from knowledge_rag.extraction.relation import Triple
from .schema import GraphSchema


class GraphManager:
    """
    Neo4j Knowledge Graph manager.

    CRUD operations, triple saving, querying.
    """

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
    ):
        settings = get_settings()

        self.uri = uri or settings.neo4j_uri
        self.user = user or settings.neo4j_username
        self.password = password or settings.neo4j_password

        self.schema = GraphSchema()
        self._driver = None

    @property
    def driver(self):
        """Lazy loading Neo4j driver."""
        if self._driver is None:
            try:
                from neo4j import GraphDatabase
                self._driver = GraphDatabase.driver(
                    self.uri,
                    auth=(self.user, self.password),
                )
            except ImportError:
                raise GraphError("neo4j package not installed")
            except Exception as e:
                raise GraphError(f"Neo4j connection error: {e}")
        return self._driver

    def close(self):
        """Closes connection."""
        if self._driver:
            self._driver.close()
            self._driver = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @contextmanager
    def session(self):
        """Session context manager."""
        session = self.driver.session()
        try:
            yield session
        finally:
            session.close()

    def test_connection(self) -> bool:
        """Tests connection."""
        try:
            with self.session() as session:
                result = session.run("RETURN 1 AS test")
                return result.single()["test"] == 1
        except Exception:
            return False

    def setup_schema(self):
        """Creates schema constraints."""
        with self.session() as session:
            for constraint in self.schema.get_all_constraints():
                try:
                    session.run(constraint)
                except Exception:
                    pass

    def query(self, cypher: str, params: Optional[Dict] = None) -> List[Dict]:
        """Runs Cypher query."""
        with self.session() as session:
            result = session.run(cypher, params or {})
            return [record.data() for record in result]

    def create_node(self, label: str, properties: Dict[str, Any]) -> Optional[int]:
        """Creates a node."""
        cypher = f"""
        MERGE (n:{label} {{name: $name}})
        SET n += $props
        RETURN id(n) AS node_id
        """

        with self.session() as session:
            result = session.run(
                cypher, name=properties.get("name"), props=properties)
            record = result.single()
            return record["node_id"] if record else None

    def create_relationship(
        self,
        source_label: str,
        source_name: str,
        rel_type: str,
        target_label: str,
        target_name: str,
    ) -> bool:
        """Creates a relationship."""
        cypher = f"""
        MERGE (s:{source_label} {{name: $source}})
        MERGE (t:{target_label} {{name: $target}})
        MERGE (s)-[:{rel_type}]->(t)
        """

        with self.session() as session:
            session.run(cypher, source=source_name, target=target_name)
            return True

    def save_triple(self, triple: Triple) -> bool:
        """Saves a triple."""
        s_label = triple.subject_type.value.title() if triple.subject_type else "Entity"
        o_label = triple.object_type.value.title() if triple.object_type else "Entity"
        rel_type = triple.predicate.upper().replace(" ", "_")

        return self.create_relationship(
            source_label=s_label,
            source_name=triple.subject,
            rel_type=rel_type,
            target_label=o_label,
            target_name=triple.object,
        )

    def save_triples(self, triples: List[Triple]) -> int:
        """Saves multiple triples."""
        count = sum(1 for t in triples if self.save_triple(t))
        return count

    def get_stats(self) -> Dict[str, int]:
        """Gets graph statistics."""
        with self.session() as session:
            node_count = session.run(
                "MATCH (n) RETURN count(n) AS c").single()["c"]
            rel_count = session.run(
                "MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]

        return {"nodes": node_count, "relationships": rel_count}

    def clear(self):
        """Deletes all data."""
        with self.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
