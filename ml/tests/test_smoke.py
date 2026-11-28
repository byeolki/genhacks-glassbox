import glassbox_ml


def test_package_exposes_version_string() -> None:
    assert isinstance(glassbox_ml.__version__, str)
    assert glassbox_ml.__version__
