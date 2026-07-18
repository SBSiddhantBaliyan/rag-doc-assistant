# Pydantic Data Validation

## The core idea

Pydantic models describe the *shape* your data should have using ordinary
Python type hints, and enforce that shape at runtime. Where a plain
dataclass just stores whatever you hand it, a Pydantic `BaseModel` actively
validates and, where possible, coerces input on construction:

```python
from pydantic import BaseModel

class User(BaseModel):
    id: int
    name: str
    is_active: bool = True

u = User(id="123", name="Alice")  # "123" coerced to int 123
```

If a field can't be coerced to its declared type, Pydantic raises a
`ValidationError` listing every failing field at once, rather than stopping
at the first one — useful for surfacing all problems with a request payload
in a single response instead of round-tripping error-by-error.

## Field constraints

Beyond basic types, `Field()` adds constraints that are validated the same
way:

```python
from pydantic import BaseModel, Field

class Product(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    price: float = Field(..., gt=0)
    tags: list[str] = Field(default_factory=list, max_length=10)
```

`gt`, `ge`, `lt`, `le` handle numeric bounds; `min_length`/`max_length` handle
strings and collections; `pattern` validates strings against a regex.

## Custom validators

For rules that a type annotation and `Field()` constraints can't express,
`@field_validator` (Pydantic v2) runs custom logic against a specific field:

```python
from pydantic import BaseModel, field_validator

class SignupRequest(BaseModel):
    email: str
    password: str

    @field_validator("password")
    @classmethod
    def password_strength(cls, v: str) -> str:
        if len(v) < 8:
            raise ValueError("password must be at least 8 characters")
        return v
```

`@model_validator` runs after all fields are individually validated, for
rules that depend on more than one field at once (e.g. "password and
confirm_password must match").

## Nested models

Models can contain other models, and validation recurses through the whole
structure:

```python
class Address(BaseModel):
    city: str
    zip_code: str

class User(BaseModel):
    name: str
    address: Address
```

Passing a plain dict for `address` works — Pydantic constructs the nested
`Address` model and validates it as part of validating `User`.

## Why this matters for APIs

FastAPI uses Pydantic models directly as request/response schemas. A request
body typed as a Pydantic model gets validated before your endpoint function
ever runs — invalid input never reaches your business logic, and FastAPI
automatically returns a 422 response with the validation error details. The
same model doubles as the source of the OpenAPI schema shown in
`/docs`, so the validation rules and the API documentation can't drift apart.

## Serialization

`model_dump()` converts a model back to a plain dict (`model_dump_json()` for
a JSON string), with options to include/exclude specific fields, exclude
unset fields (useful for PATCH-style partial updates), or use field aliases.
