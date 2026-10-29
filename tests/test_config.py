from src import config


def test_feature_groups_partition_raw_columns() -> None:
    features = config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES
    assert len(features) == len(set(features))
    expected = set(config.RAW_COLUMNS) - set(config.DROP_COLUMNS) - {config.TARGET}
    assert set(features) == expected


def test_sensitive_and_id_columns_are_not_features() -> None:
    features = set(config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES)
    assert {"customerID", "gender"} <= set(config.DROP_COLUMNS)
    assert not features & {"customerID", "gender"}


def test_split_fractions_and_seed() -> None:
    assert config.SEED == 42
    assert config.VAL_SIZE == config.TEST_SIZE == 0.15
