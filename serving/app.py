"""FastAPI app. Thin: parses the request, calls serving.service, maps errors to HTTP codes.

    uvicorn serving.app:app --port 8000
"""
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from serving.auth import Unauthorized
from serving.service import MAX_K, Conflict, NotFound, NotReady, Service

app = FastAPI(title="amazon-recsys", version="1.0")
_service: Service | None = None


def get_service() -> Service:
    global _service
    if _service is None:                      # created on first request, not at import
        from serving.auth import JWTTokens
        from serving.embedding import FastEmbedder
        from serving.repository import PostgresRepository
        _service = Service(PostgresRepository(), JWTTokens(), FastEmbedder())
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
    except Conflict as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Unauthorized as e:
        raise HTTPException(status_code=401, detail=str(e), headers={"WWW-Authenticate": "Bearer"})


class Credentials(BaseModel):
    email: str
    password: str


_bearer = HTTPBearer(auto_error=False)


def current_user(cred: HTTPAuthorizationCredentials | None = Depends(_bearer),
                 svc: Service = Depends(get_service)) -> int:
    if cred is None:
        raise HTTPException(status_code=401, detail="missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    return _call(svc.authenticate, cred.credentials)


@app.get("/recommend/{user_id}")
def recommend(user_id: str, k: int = Query(10, ge=1, le=MAX_K), svc: Service = Depends(get_service)):
    return _call(svc.recommend, user_id, k)


@app.get("/browse")
def browse(q: str = Query("", max_length=200), k: int = Query(24, ge=1, le=MAX_K),
           system: str | None = Query(None, max_length=60),
           kind: str | None = Query(None, pattern="^(game|console|accessory)$"),
           rated: str | None = Query(None, max_length=60),
           year_min: int | None = Query(None, ge=1970, le=2030),
           rating_min: float | None = Query(None, ge=1, le=5),
           rated_max: str | None = Query(None, max_length=30),
           family: str | None = Query(None, pattern="^(playstation|xbox|nintendo|pc|etc)$"),
           year_max: int | None = Query(None, ge=1970, le=2030),
           svc: Service = Depends(get_service)):
    return _call(svc.browse, q, k, system, kind, rated, year_min, rating_min, rated_max, family, year_max)


@app.get("/facets")
def facets(svc: Service = Depends(get_service)):
    return _call(svc.facets)


@app.get("/items/{item_id}")
def item(item_id: str, svc: Service = Depends(get_service)):
    return _call(svc.item, item_id)


@app.get("/popular")
def popular(k: int = Query(10, ge=1, le=MAX_K), kind: str | None = Query(None, pattern="^(game|hardware)$"),
            svc: Service = Depends(get_service)):
    return _call(svc.popular, k, kind)


@app.get("/similar/{item_id}")
def similar(item_id: str, k: int = Query(10, ge=1, le=MAX_K), svc: Service = Depends(get_service)):
    return _call(svc.similar, item_id, k)


@app.get("/search")
def search(q: str = Query(..., min_length=1, max_length=200), k: int = Query(10, ge=1, le=MAX_K),
           mode: str = Query("keyword", pattern="^(keyword|semantic|hybrid)$"),
           svc: Service = Depends(get_service)):
    return _call(svc.search, q, k, mode)


@app.post("/auth/signup", status_code=201)
def signup(body: Credentials, svc: Service = Depends(get_service)):
    return _call(svc.signup, body.email, body.password)


@app.post("/auth/login")
def login(body: Credentials, svc: Service = Depends(get_service)):
    return _call(svc.login, body.email, body.password)


@app.get("/me/wishlist")
def get_wishlist(user: int = Depends(current_user), svc: Service = Depends(get_service)):
    return _call(svc.wishlist, user)


@app.put("/me/wishlist/{item_id}")
def add_to_wishlist(item_id: str, user: int = Depends(current_user), svc: Service = Depends(get_service)):
    return _call(svc.add_to_wishlist, user, item_id)


@app.delete("/me/wishlist/{item_id}")
def remove_from_wishlist(item_id: str, user: int = Depends(current_user), svc: Service = Depends(get_service)):
    return _call(svc.remove_from_wishlist, user, item_id)


@app.get("/me/recommendations")
def my_recommendations(k: int = Query(10, ge=1, le=MAX_K), user: int = Depends(current_user),
                       svc: Service = Depends(get_service)):
    return _call(svc.wishlist_recommendations, user, k)


@app.get("/health")
def health(svc: Service = Depends(get_service)):
    return svc.health()
