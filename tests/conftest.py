import pytest


@pytest.fixture(scope="session")
def neo4j_driver():
    from neo4j import GraphDatabase

    from src.config import settings

    with GraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
    ) as driver:
        driver.verify_connectivity()
        yield driver
