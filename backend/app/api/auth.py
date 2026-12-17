from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import audit
from ..config import settings
from ..db import get_db
from ..deps import get_current_user, require_role
from ..models import User
from ..schemas import PasswordChange, TokenOut, UserCreate, UserOut, UserUpdate
from ..security import create_access_token, hash_password, verify_password

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login", response_model=TokenOut)
def login(request: Request, form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.username == form.username))
    ip = request.client.host if request.client else None
    if not user or not user.is_active or not verify_password(form.password, user.password_hash):
        audit.record("auth.login_failed", username=form.username[:64], method="POST", path="/api/auth/login",
                     status=401, ip=ip)
        raise HTTPException(401, "Wrong username or password")
    audit.record("auth.login", user_id=user.id, username=user.username, method="POST", path="/api/auth/login", ip=ip)
    return TokenOut(access_token=create_access_token(user.id, user.role), user=UserOut.model_validate(user))


@router.post("/auto", response_model=TokenOut)
def auto_login(request: Request, db: Session = Depends(get_db)):
    """AUTH_DISABLED=true: the portal opens without a login page, signed in as the first active admin.
    For a closed demo or test network only; anyone who can reach the server gets admin rights."""
    if not settings.auth_disabled:
        raise HTTPException(404, "Login required")
    user = db.scalar(select(User).where(User.role == "admin", User.is_active.is_(True)).order_by(User.id))
    if not user:
        raise HTTPException(503, "No admin account")
    audit.record("auth.auto_login", user_id=user.id, username=user.username, method="POST", path="/api/auth/auto",
                 ip=request.client.host if request.client else None)
    return TokenOut(access_token=create_access_token(user.id, user.role), user=UserOut.model_validate(user))


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)):
    return user


@router.get("/users", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db), _: User = Depends(require_role("admin"))):
    return list(db.scalars(select(User)))


@router.post("/users", response_model=UserOut)
def create_user(body: UserCreate, db: Session = Depends(get_db), _: User = Depends(require_role("admin"))):
    if body.role not in ("admin", "operator", "viewer"):
        raise HTTPException(400, "Invalid role")
    if db.scalar(select(User).where(User.username == body.username)):
        raise HTTPException(400, "Username taken")
    user = User(username=body.username, password_hash=hash_password(body.password), role=body.role)
    db.add(user)
    db.commit()
    return user


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(user_id: int, body: UserUpdate, db: Session = Depends(get_db), admin: User = Depends(require_role("admin"))):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(404)
    if body.role is not None:
        if body.role not in ("admin", "operator", "viewer"):
            raise HTTPException(400, "Invalid role")
        if user.id == admin.id and body.role != "admin":
            raise HTTPException(400, "You can't remove your own admin role")
        user.role = body.role
    if body.is_active is not None:
        if user.id == admin.id and not body.is_active:
            raise HTTPException(400, "You can't disable your own account")
        user.is_active = body.is_active
    if body.password:
        if len(body.password) < 8:
            raise HTTPException(400, "Password must be at least 8 characters")
        user.password_hash = hash_password(body.password)
    db.commit()
    return user


@router.post("/me/password")
def change_my_password(body: PasswordChange, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if not verify_password(body.current_password, user.password_hash):
        raise HTTPException(400, "Current password is incorrect")
    if len(body.new_password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters")
    user = db.merge(user)
    user.password_hash = hash_password(body.new_password)
    db.commit()
    return {"ok": True}
