# Docker Configuration for KnowledgeRAG

This directory contains Docker configuration files for running the project dependencies.

## Quick Start

```bash
# Start Neo4j
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f neo4j

# Stop services
docker-compose down
```

## Neo4j Access

Once running, access Neo4j Browser at:
- **URL**: http://localhost:7474
- **Username**: neo4j
- **Password**: knowledge_rag_2024

## Environment Variables

The following environment variables are used:

| Variable | Default | Description |
|----------|---------|-------------|
| NEO4J_AUTH | neo4j/knowledge_rag_2024 | Neo4j credentials |
| NEO4J_PLUGINS | ["apoc"] | Enabled plugins |

## Data Persistence

Data is persisted in Docker volumes:
- `neo4j_data` - Database files
- `neo4j_logs` - Log files
- `neo4j_plugins` - Plugin files

To reset data:
```bash
docker-compose down -v
docker-compose up -d
```
