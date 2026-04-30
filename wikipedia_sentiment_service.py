import logging
import os
from typing import Literal

import dspy
import requests
import wikipediaapi
from dotenv import load_dotenv
from SPARQLWrapper import JSON, SPARQLWrapper


load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
WIKIPEDIA_USER_AGENT = os.getenv("WIKIPEDIA_USER_AGENT")
WIKIPEDIA_API_URL = os.getenv("WIKIPEDIA_API_URL")
WIKIDATA_SPARQL_URL = os.getenv("WIKIDATA_SPARQL_URL")

if not OPENAI_API_KEY:
    raise ValueError("Missing OPENAI_API_KEY in .env")

if not WIKIPEDIA_USER_AGENT:
    raise ValueError("Missing WIKIPEDIA_USER_AGENT in .env")

if not WIKIPEDIA_API_URL:
    raise ValueError("Missing WIKIPEDIA_API_URL in .env")

if not WIKIDATA_SPARQL_URL:
    raise ValueError("Missing WIKIDATA_SPARQL_URL in .env")


lm = dspy.LM("openai/gpt-4o-mini")
dspy.configure(lm=lm)


def is_valid_language_code(language_code: str) -> bool:
    try:
        sparql = SPARQLWrapper(WIKIDATA_SPARQL_URL)
        sparql.setReturnFormat(JSON)

        query = f"""
        SELECT DISTINCT ?item ?itemLabel WHERE {{
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "[AUTO_LANGUAGE],mul,en". }}
          {{
            SELECT DISTINCT ?item WHERE {{
              ?item p:P424 ?statement0.
              ?statement0 (ps:P424) "{language_code}".
            }}
            LIMIT 5
          }}
        }}
        """

        sparql.setQuery(query)
        results = sparql.query().convert()
        bindings = results["results"]["bindings"]
        logger.info("Language code bindings: %s", bindings)

        return len(bindings) > 0

    except Exception as e:
        logger.warning(str(e))
        raise


def build_wikipedia_client(language_code: str):
    return wikipediaapi.Wikipedia(
        user_agent=WIKIPEDIA_USER_AGENT,
        language=language_code,
    )


def get_wikipedia_article(query: str, language_code: str) -> dict:
    """Search Wikipedia in the requested language, then fetch the best article summary."""
    try:
        wiki = build_wikipedia_client(language_code)
        api_url = WIKIPEDIA_API_URL.replace("en.wikipedia.org", f"{language_code}.wikipedia.org")

        params = {
            "action": "opensearch",
            "search": query,
            "limit": 1,
            "namespace": 0,
            "format": "json",
        }

        response = requests.get(api_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        titles = data[1]
        if not titles:
            raise ValueError(
                f"No Wikipedia article found for: {query} in language '{language_code}'"
            )

        best_title = titles[0]
        page = wiki.page(best_title)

        if not page.exists():
            raise ValueError(
                f"No Wikipedia article found for: {query} in language '{language_code}'"
            )

        text = page.summary.strip()
        if not text:
            raise ValueError(
                f"Wikipedia article found for '{best_title}', but no summary text was available."
            )

        logger.info("Wikipedia article found for %s", best_title)

        return {
            "title": page.title,
            "summary": text,
            "url": page.fullurl,
            "language": language_code,
        }

    except Exception as e:
        logger.warning(str(e))
        raise


class ArticleSentiment(dspy.Signature):
    """Read the Wikipedia article in its original language. Return the sentiment and rationale in English only."""
    article_text: str = dspy.InputField(desc="Wikipedia article content, possibly non-English")
    sentiment: Literal["happy", "sad", "traumatic", "anxious", "excited"] = dspy.OutputField(
        desc="Best matching overall sentiment label, in English"
    )
    rationale: str = dspy.OutputField(
        desc="Short explanation in English for why this label best fits the article"
    )


classify_sentiment = dspy.ChainOfThought(ArticleSentiment)


def analyze_request(user_request: str, language_code: str):
    try:
        article = get_wikipedia_article(user_request, language_code)
        article_text = (
            f"Title: {article['title']}\n"
            f"Language: {article['language']}\n\n"
            f"Article:\n{article['summary']}"
        )
        result = classify_sentiment(article_text=article_text)

        logger.info("Sentiments analyzed and classified for %s", article["title"])

        return {
            "request": user_request,
            "language": article["language"],
            "article_title": article["title"],
            "article_url": article["url"],
            "sentiment": result.sentiment,
            "rationale": result.rationale,
            "article_preview": article_text[:500],
        }

    except Exception as e:
        logger.warning(str(e))
        raise
