"""FastAPI app. Thin: parses the request, calls serving.service, maps errors to HTTP codes.

    uvicorn serving.app:app --port 8000
"""
from fastapi import Depends, FastAPI, HTTPException, Query

from serving.service import MAX_K, NotFound, NotReady, Service

app = FastAPI(title="amazon-recsys", version="1.0")
_service: Service | None = None


def get_service() -> Service:
    global _service
    if _service is None:                      # created on first request, not at import
        from serving.repository import PostgresRepository
        _service = Service(PostgresRepository())
    return _service


def _call(fn, *args):
    try:
        return fn(*args)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except NotFound as e:
        raise HTTPException(status_code=404, detail=str(e))
    except NotReady as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/recommend/{user_id}")
def recommend(user_id: str, k: int = Query(10, ge=1, le=MAX_K), svc: Service = Depends(get_service)):
    return _call(svc.recommend, user_id, k)


@app.get("/similar/{item_id}")
def similar(item_id: str, k: int = Query(10, ge=1, le=MAX_K), svc: Service = Depends(get_service)):
    return _call(svc.similar, item_id, k)


@app.get("/search")
def search(q: str = Query(..., min_length=1, max_length=200), k: int = Query(10, ge=1, le=MAX_K),
           svc: Service = Depends(get_service)):
    return _call(svc.search, q, k)


@app.get("/health")
def health(svc: Service = Depends(get_service)):
    return svc.health()
