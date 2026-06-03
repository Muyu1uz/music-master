from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jwt
from fastapi import Header, HTTPException


@dataclass(frozen=True)
class Principal:
    user_id: str
    tenant_id: str
    scopes: set[str]
    roles: set[str]
    raw_claims: dict[str, Any]


class JwtAuthenticator:
    def __init__(self, secret: str, algorithms: list[str] | None = None) -> None:
        self.secret = secret
        self.algorithms = algorithms or ["HS256"]

    def decode(self, token: str) -> Principal:
        try:
            claims = jwt.decode(token, self.secret, algorithms=self.algorithms)
        except jwt.PyJWTError as exc:
            raise HTTPException(status_code=401, detail="invalid token") from exc
        return Principal(
            user_id=str(claims.get("sub") or claims.get("user_id") or ""),
            tenant_id=str(claims.get("tenant_id") or "default"),
            scopes=set(claims.get("scopes") or []),
            roles=set(claims.get("roles") or []),
            raw_claims=claims,
        )

    async def require_principal(self, authorization: str = Header(...)) -> Principal:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise HTTPException(status_code=401, detail="missing bearer token")
        principal = self.decode(token)
        if not principal.user_id:
            raise HTTPException(status_code=401, detail="token missing subject")
        return principal


def assert_scopes(principal: Principal, required: list[str]) -> None:
    missing = [scope for scope in required if scope not in principal.scopes]
    if missing:
        raise HTTPException(status_code=403, detail={"missing_scopes": missing})
