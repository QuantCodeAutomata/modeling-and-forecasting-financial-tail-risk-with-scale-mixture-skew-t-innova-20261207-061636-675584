import os

import pytest



def pytest_configure(config):
    config.addinivalue_line("markers", "market_data: uses a reduced slice of Brent futures loaded through data/data_loader.py")


@pytest.fixture(scope="session")
def brent_slice(request):
    """Reduced Brent slice (about 600 observations), cached under pytest's cache directory."""
    if not os.environ.get("DATALOADER_API_KEY"):
        pytest.skip("DATALOADER_API_KEY is not set")
    import pandas as pd

    from data.data_loader import load_brent_series

    path = request.config.cache.mkdir("brent") / "slice.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    x = load_brent_series("2018-06-01", "2020-12-31")
    x.to_csv(path)
    return x
