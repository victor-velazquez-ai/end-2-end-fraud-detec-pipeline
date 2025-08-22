
from pydantic import BaseModel, Field
from typing import List

class Transaction(BaseModel):
    amount: float = Field(..., ge=0)
    time_since_last_tx: float = Field(..., ge=0)
    merchant_category: str
    country: str
    user_age: int = Field(..., ge=0, le=120)
    device_type: str
    num_prev_frauds: int = Field(..., ge=0)
    chargeback_ratio: float = Field(..., ge=0, le=1)
    is_international: int = Field(..., ge=0, le=1)
    tx_hour: int = Field(..., ge=0, le=23)
    tx_dayofweek: int = Field(..., ge=0, le=6)

class BatchRequest(BaseModel):
    items: List[Transaction]
