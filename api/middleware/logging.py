import time,logging
from starlette.middleware.base import BaseHTTPMiddleware
logger=logging.getLogger("uvicorn.access")
class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self,request,call_next):
        t0=time.time(); resp=await call_next(request)
        logger.info(f"{request.method} {request.url.path} → {resp.status_code} ({(time.time()-t0)*1000:.0f}ms)")
        return resp
