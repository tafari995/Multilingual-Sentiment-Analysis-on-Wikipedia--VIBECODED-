import os

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from wikipedia_sentiment_service import analyze_request, is_valid_language_code, logger


load_dotenv()

SERVICE_API_KEY = os.getenv("SERVICE_API_KEY")

if not SERVICE_API_KEY:
    raise ValueError("Missing SERVICE_API_KEY in .env")


app = FastAPI(
    title="Wikipedia Sentiment API",
    version="1.0.0",
    description="Fetch a Wikipedia article in a requested language and classify its overall sentiment in English.",
)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(api_key: str = Depends(api_key_header)) -> str:
    if api_key != SERVICE_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
    return api_key


class AnalyzeRequest(BaseModel):
    user_request: str = Field(..., min_length=1, description="Topic or Wikipedia article request")
    language_code: str = Field(..., min_length=1, description="Wikipedia language code, e.g. en, es, fr, de")


class AnalyzeResponse(BaseModel):
    request: str
    language: str
    article_title: str
    article_url: str
    sentiment: str
    rationale: str
    article_preview: str


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_article(
    payload: AnalyzeRequest,
    _: str = Depends(verify_api_key),
):
    language_code = payload.language_code.strip().lower()
    user_request = payload.user_request.strip()

    if not is_valid_language_code(language_code):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid language code: '{language_code}'",
        )

    try:
        result = analyze_request(user_request, language_code)
        return AnalyzeResponse(**result)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        logger.warning(str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error.",
        ) from e
