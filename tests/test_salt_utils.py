
import datetime
import pandas as pd
import pytest

import salt_utils


def test_prepare_orders_fills_defaults():
    data = pd.DataFrame({
        "SOLDTOPARTY": ["10001"],
        "PRODUCT": ["20001"]
    })

    fixed_time = datetime.datetime(2024, 1, 2, 15, 30)

    result = salt_utils.prepare_orders(
        data,
        customer_geo={"10001": ("IN", "KA")},
        now=fixed_time
    )

    assert len(result) == 1
    assert list(result.columns) == salt_utils.ORDER_FIELDS
    assert result.iloc[0]["SOLDTOPARTY"] == "10001"
    assert result.iloc[0]["PRODUCT"] == "20001"
    assert result.iloc[0]["SOLD_COUNTRY"] == "IN"
    assert result.iloc[0]["SOLD_REGION"] == "KA"
    assert result.iloc[0]["WEEKDAY"] == 1
    assert result.iloc[0]["HOUR"] == 15
    assert result.iloc[0]["ITEM_NO"] == 10


def test_prepare_orders_rejects_missing_required_columns():
    data = pd.DataFrame({
        "SOLDTOPARTY": ["10001"]
    })

    with pytest.raises(ValueError, match="PRODUCT"):
        salt_utils.prepare_orders(data)
