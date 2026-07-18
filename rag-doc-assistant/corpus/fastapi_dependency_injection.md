# FastAPI Dependency Injection

## What a dependency is

In FastAPI, a dependency is any callable — a function, or a class with a
`__call__` method — that FastAPI runs before your path operation function,
and whose return value is passed into your endpoint as an argument. You
declare a dependency using `Depends()`:

```python
from fastapi import Depends, FastAPI

app = FastAPI()

def get_query_param(q: str | None = None):
    return {"q": q}

@app.get("/items/")
def read_items(commons: dict = Depends(get_query_param)):
    return commons
```

FastAPI calls `get_query_param` for every request to `/items/`, and injects
its return value as `commons`.

## Why use dependencies instead of calling functions directly

You could just call a helper function inside your endpoint body. Dependencies
exist for cases where that's not enough:

- **Shared logic across many endpoints.** Database session creation, current-user
  authentication, and pagination parameters are the classic examples. Define
  once, reuse via `Depends()` everywhere.
- **Automatic validation and documentation.** If a dependency declares typed
  parameters (query params, headers), FastAPI validates them and includes
  them in the OpenAPI schema, exactly like a path operation's own parameters.
- **Resource lifecycle management.** A dependency using `yield` can run setup
  code before the request and teardown code after, even if an exception was
  raised in the endpoint — this is the standard pattern for DB sessions.

## Dependencies with yield

```python
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
```

Everything before `yield` runs before the request is handled; everything
after runs after the response is sent (or if an exception propagates up).
This guarantees the session is closed even if the endpoint raises.

## Sub-dependencies

Dependencies can themselves depend on other dependencies, and FastAPI
resolves the whole tree, caching each dependency's result per-request by
default (so if two different dependencies both depend on `get_db`, the
database session is only created once per request, not twice).

```python
def get_current_user(token: str = Depends(oauth2_scheme)):
    return decode_token(token)

def get_current_active_user(user=Depends(get_current_user)):
    if not user.is_active:
        raise HTTPException(400, "Inactive user")
    return user
```

## Class-based dependencies

Any callable works, including classes, which is useful when a dependency
needs configuration:

```python
class RateLimiter:
    def __init__(self, max_calls: int):
        self.max_calls = max_calls

    def __call__(self, request: Request):
        # check request rate against self.max_calls
        ...

@app.get("/limited")
def limited_endpoint(rl=Depends(RateLimiter(max_calls=5))):
    ...
```

## Dependencies at the router or app level

Dependencies don't have to be declared per-endpoint. You can attach them to
an entire `APIRouter` or the whole `FastAPI` app, which is the common pattern
for things like "every endpoint under `/admin` requires an authenticated
admin user" without repeating `Depends(require_admin)` on every route.
