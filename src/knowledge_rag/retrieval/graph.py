"""Graph retrieval module."""

from typing import List, Optional, Dict, Any

from langchain_core.prompts import ChatPromptTemplate

from knowledge_rag.core.llm import create_llm
from knowledge_rag.core.exceptions import GraphError
from knowledge_rag.config import get_settings
from .vector import RetrievalResult


class GraphRetriever:
    """
    Neo4j-based graph retriever.

    Attributes:
        neo4j_uri: Neo4j connection URI
    """

    ENTITY_PROMPT = """Extract key entities from the following query.
List only names, technologies, or concepts.

Query: {query}

List entities separated by commas:"""

    def __init__(
        self,
        neo4j_uri: Optional[str] = None,
        neo4j_username: Optional[str] = None,
        neo4j_password: Optional[str] = None,
    ):
        settings = get_settings()

        self.neo4j_uri = neo4j_uri or settings.neo4j_uri
        self.neo4j_username = neo4j_username or settings.neo4j_username
        self.neo4j_password = neo4j_password or settings.neo4j_password

        self._driver = None
        self._llm = None

    @property
    def driver(self):
        """Lazy loading Neo4j driver."""
        if self._driver is None:
            try:
                from neo4j import GraphDatabase
                self._driver = GraphDatabase.driver(
                    self.neo4j_uri,
                    auth=(self.neo4j_username, self.neo4j_password),
                )
            except ImportError:
                return None
            except Exception:
                return None
        return self._driver

    @property
    def llm(self):
        """Lazy loading LLM."""
        if self._llm is None:
            self._llm = create_llm(temperature=0)
        return self._llm

    def is_connected(self) -> bool:
        """Checks connection status."""
        if self.driver is None:
            return False
        try:
            with self.driver.session() as session:
                session.run("RETURN 1")
            return True
        except Exception:
            return False

    def extract_entities(self, query: str) -> List[str]:
        """Extracts entities from query."""
        prompt = ChatPromptTemplate.from_template(self.ENTITY_PROMPT)

        try:
            result = (prompt | self.llm).invoke({"query": query})

            if "<think>" in result:
                result = result.split("</think>")[-1]

            entities = [e.strip() for e in result.split(",") if e.strip()]
            return entities[:5]
        except Exception:
            return []

    def search(
        self,
        query: str,
        max_depth: int = 2,
        limit: int = 10,
    ) -> List[RetrievalResult]:
        """
        Performs graph search.

        Args:
            query: Search query
            max_depth: Traversal depth
            limit: Result limit

        Returns:
            List[RetrievalResult]: Results
        """
        entities = self.extract_entities(query)

        if not entities:
            return []

        all_results = []
        for entity in entities:
            results = self.search_by_entity(entity, max_depth, limit)
            all_results.extend(results)

        # Deduplicate
        seen = set()
        unique = []
        for r in all_results:
            if r.content not in seen:
                seen.add(r.content)
                unique.append(r)

        return unique[:limit]

    def search_by_entity(
        self,
        entity_name: str,
        max_depth: int = 2,
        limit: int = 10,
    ) -> List[RetrievalResult]:
        """Entity-based search."""
        if not self.is_connected():
            return self._mock_search(entity_name)

        cypher = f"""
        MATCH (n)-[r*1..{max_depth}]-(m)
        WHERE toLower(n.name) CONTAINS toLower($name)
        RETURN n.name AS source, [rel IN r | type(rel)] AS relations, m.name AS target
        LIMIT $limit
        """

        results = []
        try:
            with self.driver.session() as session:
                records = session.run(cypher, name=entity_name, limit=limit)

                for record in records:
                    rel_text = " -> ".join(record["relations"]
                                           ) if record["relations"] else "related_to"
                    content = f"{record['source']} --[{rel_text}]--> {record['target']}"

                    results.append(RetrievalResult(
                        content=content,
                        source="knowledge_graph",
                        score=1.0,
                        metadata={
                            "source_entity": record["source"], "target_entity": record["target"]},
                        retrieval_type="graph",
                    ))
        except Exception:
            pass

        return results

    def _mock_search(self, entity_name: str) -> List[RetrievalResult]:
        """Mock data for testing."""
        mock_data = {
            "python": [("Python", "CREATED_BY", "Guido van Rossum")],
            "langchain": [("LangChain", "FOUNDED_BY", "Harrison Chase")],
        }

        relations = mock_data.get(entity_name.lower(), [])

        return [
            RetrievalResult(
                content=f"{s} --[{r}]--> {t}",
                source="mock_graph",
                score=1.0,
                metadata={},
                retrieval_type="graph_mock",
            )
            for s, r, t in relations
        ]

    def close(self):
        """Closes connection."""
        if self._driver:
            self._driver.close()
