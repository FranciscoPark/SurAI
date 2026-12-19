import json

import numpy as np
import pytest

from surai.cli import main
from surai.pipeline import _json_default


def test_help(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    assert "analyze" in capsys.readouterr().out


def test_json_default_handles_numpy():
    s = json.dumps({"a": np.int64(3), "b": np.float32(0.5), "c": np.bool_(True), "d": np.zeros(2)},
                   default=_json_default)
    assert json.loads(s) == {"a": 3, "b": 0.5, "c": True, "d": [0.0, 0.0]}
