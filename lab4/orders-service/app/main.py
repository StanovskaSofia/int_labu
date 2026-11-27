import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from dotenv import load_dotenv
from fastapi import BackgroundTasks, Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.security import OAuth2PasswordRequestForm
from . import crud, models, schemas, security
from sqlalchemy.orm import Session
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    stop_after_delay,
    wait_exponential,
)

from .database import Base, SessionLocal, engine, get_db

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger("orders-api")

FORECAST_URL = os.getenv(
    "FORECAST_URL",
    "http://forecast-api:8001",
)

FORECAST_TIMEOUT = float(
    os.getenv("FORECAST_TIMEOUT", "3.0")
)

BATCH_MAX_ITEMS = int(os.getenv("BATCH_MAX_ITEMS", "50")) 

PREDICTION_FIELDS = {
    "gr_liv_area",
    "total_bsmt_sf",
    "garage_area",
    "year_built",
    "overall_qual",
    "ms_zoning",
}

Base.metadata.create_all(bind=engine)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create one shared async HTTP client at startup."""
    app.state.http = httpx.AsyncClient(timeout=FORECAST_TIMEOUT)
    yield
    await app.state.http.aclose()


app = FastAPI(
    title="Orders API",
    version="0.1.0",
    lifespan=lifespan,
)


@retry(
    stop=stop_after_attempt(3) | stop_after_delay(FORECAST_TIMEOUT),
    wait=wait_exponential(multiplier=0.3, max=2),
    retry=retry_if_exception_type(
        (httpx.ConnectError, httpx.TimeoutException)
    ),
    reraise=True,
)
def _request_prediction(payload: dict) -> tuple[float, str]:
    """Request a price prediction from the forecasting service.

    Retry only transient network failures such as connection errors
    and timeouts. HTTP errors are not retried.
    """
    response = httpx.post(
        f"{FORECAST_URL}/predict",
        json=payload,
        timeout=FORECAST_TIMEOUT,
    )
    response.raise_for_status()

    data = response.json()
    return float(data["predicted_price"]), str(data["model_version"])

async def _request_prediction_async(
    client: httpx.AsyncClient, payload: dict
) -> tuple[float, str]:
    response = await client.post(
        f"{FORECAST_URL}/predict",
        json=payload,
        timeout=FORECAST_TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()
    return float(data["predicted_price"]), str(data["model_version"])

def _process_prediction(order_id: int) -> None:
    with SessionLocal() as db:
        order = crud.get_order(db, order_id)
        if order is None:
            logger.info("order_id=%s result=skipped (deleted before start)", order_id)
            return
        payload = {f: getattr(order, f) for f in PREDICTION_FIELDS}

    try:
        price, version = _request_prediction(payload)
        status = "priced"
    except Exception as exc:
        logger.error("order_id=%s forecast failed: %s", order_id, exc)
        price, version = None, None
        status = "failed"

    with SessionLocal() as db:
        order = crud.get_order(db, order_id)
        if order is None:
            logger.info("order_id=%s result=skipped (deleted during processing)", order_id)
            return
        crud.set_prediction(db, order, price, status, version)

    logger.info("order_id=%s result=%s price=%s", order_id, status, price)

@app.get("/health")
def health() -> dict[str, str]:
    """Return the health status of the Orders API."""
    return {"status": "ok"}

@app.post("/auth/register", response_model=schemas.UserOut, status_code=201)
def register(data: schemas.UserCreate, db: Session = Depends(get_db)):
    if crud.get_user_by_username(db, data.username):
        raise HTTPException(status_code=409, detail="Username already taken.")
    return crud.create_user(db, data.username, security.hash_password(data.password))


@app.post("/auth/login", response_model=schemas.Token)
def login(
    form: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    user = crud.get_user_by_username(db, form.username)
    if (
        user is None
        or not user.is_active
        or not security.verify_password(form.password, user.hashed_password)
    ):
        raise HTTPException(
            status_code=401,
            detail="Incorrect username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return schemas.Token(access_token=security.create_access_token(user.username))


@app.get("/auth/me", response_model=schemas.UserOut)
def me(user: models.User = Depends(security.get_current_user)):
    return user

@app.post(
    "/orders",
    response_model=schemas.OrderRead,
    status_code=202,
    dependencies=[Depends(security.get_current_user)],
)
def create_order(
    data: schemas.OrderCreate,
    background_tasks: BackgroundTasks,
    response: Response,
    db: Session = Depends(get_db),
):
    """Save the order as 'pending' and compute the forecast in background."""
    order = crud.create_order(db, data)
    background_tasks.add_task(_process_prediction, order.id)
    response.headers["Location"] = f"/orders/{order.id}"
    return order

BatchBody = Annotated[
    list[schemas.OrderCreate],
    Body(min_length=1, max_length=BATCH_MAX_ITEMS),
]


@app.post(
    "/orders/batch",
    response_model=schemas.BatchResponse,
    response_model_exclude_none=True,
    dependencies=[Depends(security.get_current_user)],
)
async def create_orders_batch(
    items: BatchBody,
    request: Request,
    db: Session = Depends(get_db),
):
    client: httpx.AsyncClient = request.app.state.http

    outcomes = await asyncio.gather(
        *(_request_prediction_async(client, i.model_dump()) for i in items),
        return_exceptions=True,
    )

    prices: list[tuple[float, str] | None] = []
    for idx, outcome in enumerate(outcomes):
        if isinstance(outcome, BaseException):
            logger.error("Batch item %d: forecast failed: %r", idx, outcome)
            prices.append(None)
        else:
            prices.append(outcome)

    orders = await run_in_threadpool(crud.create_orders, db, items, prices)

    results = [
        schemas.BatchItemResult(
            index=idx,
            order_id=order.id,
            status="priced" if order.predicted_price is not None else "failed",
            predicted_price=order.predicted_price,
            error=None if order.predicted_price is not None else "ForecastUnavailable",
        )
        for idx, order in enumerate(orders)
    ]
    return schemas.BatchResponse(total=len(results), results=results)

@app.get(
    "/orders",
    response_model=list[schemas.OrderRead],
    dependencies=[Depends(security.get_current_user)],
)
def list_orders(
    limit: int = 20,
    offset: int = 0,
    db: Session = Depends(get_db),
):
    """Return a paginated list of orders."""
    if limit < 1 or limit > 100:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 100.",
        )

    if offset < 0:
        raise HTTPException(
            status_code=400,
            detail="Offset must be non-negative.",
        )

    return crud.list_orders(
        db,
        limit,
        offset,
    )


@app.get(
    "/orders/{oid}",
    response_model=schemas.OrderRead,
    dependencies=[Depends(security.get_current_user)],
)
def get_order(
    oid: int,
    db: Session = Depends(get_db),
):
    """Return a single order by ID."""
    order = crud.get_order(db, oid)

    if order is None:
        raise HTTPException(
            status_code=404,
            detail="Order not found.",
        )

    return order


@app.patch(
    "/orders/{oid}",
    response_model=schemas.OrderRead,
    dependencies=[Depends(security.get_current_user)],
)
def update_order(
    oid: int,
    data: schemas.OrderUpdate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    order = crud.get_order(db, oid)

    if order is None:
        raise HTTPException(
            status_code=404,
            detail="Order not found.",
        )

    updates = data.model_dump(exclude_unset=True)

    should_repredict = bool(PREDICTION_FIELDS.intersection(updates))

    order = crud.update_order(
        db,
        order,
        data,
        reset_prediction=should_repredict,
    )

    if should_repredict:
        background_tasks.add_task(_process_prediction, order.id)

    return order


@app.delete(
    "/orders/{oid}",
    status_code=204,
    dependencies=[Depends(security.get_current_user)],
)
def delete_order(
    oid: int,
    db: Session = Depends(get_db),
) -> None:
    """Delete an existing order."""
    order = crud.get_order(db, oid)

    if order is None:
        raise HTTPException(
            status_code=404,
            detail="Order not found.",
        )

    crud.delete_order(db, order)
