"""原任务二元多数票、EM 与 BRPTD 适配对照。"""

from pathlib import Path

import numpy as np
import pytest

from brptd.literature.categorical import binary_trace, change, em, labels


def test_binary_observations_and_original_success_denominator(tmp_path: Path) -> None:
    path = tmp_path / "answers.csv"
    content = "question,worker,answer\n0,0,1\n0,1,1\n0,2,0\n1,1,0\n1,0,0\n1,2,1\n"
    path.write_text(content, encoding="utf8")
    matrix = labels(path, 2)
    assert em(matrix).tolist() == [1, 0]
    assert binary_trace(matrix, np.array([1, 0]))[0].tolist() == [1, 0]
    assert change(np.array([0, 1, 1]), np.array([0, 0, 1]), np.array([1, 1, 1])) == (1, 2, 0.5)
    path.write_text(content + "0,0,1\n", encoding="utf8")
    with pytest.raises(ValueError, match="重复"):
        labels(path, 2)
