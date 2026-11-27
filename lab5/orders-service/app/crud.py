from sqlalchemy import select
from sqlalchemy.orm import Session

from . import models, schemas


def create_order(db: Session, data: schemas.OrderCreate) -> models.Order:
    order = models.Order(
        **data.model_dump(),
        predicted_price=None,
        status="pending",
    )

    db.add(order)
    db.commit()
    db.refresh(order)

    return order

def create_orders(
    db: Session,
    items: list[schemas.OrderCreate],
    results: list[tuple[float, str] | None],
) -> list[models.Order]:
    orders = [
        models.Order(
            **item.model_dump(),
            predicted_price=r[0] if r else None,
            model_version=r[1] if r else None,
            status="priced" if r else "failed",
        )
        for item, r in zip(items, results)
    ]
    db.add_all(orders)
    db.commit()
    for order in orders:
        db.refresh(order)
    return orders


def get_order(db: Session, oid: int) -> models.Order | None:
    """Retrieve an order by its ID."""
    return db.get(models.Order, oid)


def list_orders(
    db: Session,
    limit: int = 20,
    offset: int = 0,
) -> list[models.Order]:
    """Return orders sorted by ID in descending order."""
    return list(
        db.scalars(
            select(models.Order)
            .order_by(models.Order.id.desc())
            .limit(limit)
            .offset(offset)
        )
    )


def update_order(
    db: Session,
    order: models.Order,
    data: schemas.OrderUpdate,
    reset_prediction: bool = False,
) -> models.Order:
    for key, value in data.model_dump(exclude_unset=True).items():
        setattr(order, key, value)

    if reset_prediction:
        order.predicted_price = None
        order.model_version = None
        order.status = "pending"

    db.commit()
    db.refresh(order)

    return order


def delete_order(db: Session, order: models.Order) -> None:
    """Delete an existing order from the database."""
    db.delete(order)
    db.commit()

def set_prediction(
    db: Session,
    order: models.Order,
    price: float | None,
    status: str,
    model_version: str | None = None,
) -> models.Order:
    order.predicted_price = price
    order.status = status
    order.model_version = model_version
    db.commit()
    db.refresh(order)
    return order

def get_user_by_username(db: Session, username: str) -> models.User | None:
    return db.scalar(select(models.User).where(models.User.username == username))

def create_user(db: Session, username: str, hashed_password: str) -> models.User:
    user = models.User(username=username, hashed_password=hashed_password)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user