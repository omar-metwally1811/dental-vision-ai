import os
from fastapi import HTTPException,Security
from fastapi.security import APIKeyHeader
API_KEY_HEADER=APIKeyHeader(name="X-API-Key",auto_error=False)
VALID_KEY=os.getenv("SECRET_KEY","dev-key")
async def verify_api_key(api_key:str=Security(API_KEY_HEADER)):
    if not api_key or api_key!=VALID_KEY: raise HTTPException(403,"Invalid API key")
    return api_key
