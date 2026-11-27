from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class OrderCreate(BaseModel):
    """Request schema for creating a new order."""

    client_name: str = Field(
        min_length=2,
        max_length=120,
        description="Client name.",
    )

    gr_liv_area: float = Field(
        gt=0,
        le=10_000,
        description="Above-ground living area in square feet.",
    )

    total_bsmt_sf: float = Field(
        ge=0,
        le=10_000,
        description="Total basement area in square feet.",
    )

    garage_area: float = Field(
        ge=0,
        le=2_000,
        description="Garage area in square feet.",
    )

    year_built: int = Field(
        ge=1872,
        le=2010,
        description="Original construction year.",
    )

    overall_qual: int = Field(
        ge=1,
        le=10,
        description="Overall material and finish quality, rated from 1 to 10.",
    )

    ms_zoning: str = Field(
        min_length=1,
        max_length=10,
        description="General zoning classification.",
    )


class OrderUpdate(BaseModel):
    client_name: str | None = Field(
        default=None,
        min_length=2,
        max_length=120,
    )

    gr_liv_area: float | None = Field(
        default=None,
        gt=0,
        le=10000,
    )

    total_bsmt_sf: float | None = Field(
        default=None,
        ge=0,
        le=10000,
    )

    garage_area: float | None = Field(
        default=None,
        ge=0,
        le=2000,
    )

    year_built: int | None = Field(
        default=None,
        ge=1872,
        le=2010,
    )

    overall_qual: int | None = Field(
        default=None,
        ge=1,
        le=10,
    )

    ms_zoning: str | None = Field(
        default=None,
        min_length=1,
        max_length=10,
    )


class OrderRead(BaseModel):
    """Response schema representing an order."""

    model_config = {"from_attributes": True}

    id: int
    client_name: str

    gr_liv_area: float
    total_bsmt_sf: float
    garage_area: float
    year_built: int
    overall_qual: int
    ms_zoning: str

    predicted_price: float | None
    model_version: str | None
    status: str
    created_at: datetime

class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str

    @field_validator("password")
    @classmethod
    def check_password(cls, v: str) -> str:
        if not 8 <= len(v.encode()) <= 72:
            raise ValueError("Password must be 8-72 bytes")
        return v


class UserOut(BaseModel):
    model_config = {"from_attributes": True}

    id: int
    username: str
    is_active: bool
    created_at: datetime


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"

class BatchItemResult(BaseModel):
    index: int
    order_id: int
    status: str
    predicted_price: float | None = None
    error: str | None = None


class BatchResponse(BaseModel):
    total: int
    results: list[BatchItemResult]