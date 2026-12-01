import io
import zipfile

import pytest

from pipeline.download import extract_csvs


def test_extract_only_csv_members(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("GR2023/gr2023.csv", "UNITID\n1\n")
        z.writestr("GR2023/readme.py", "print('never run')")
    assert [p.name for p in extract_csvs(buf.getvalue(), tmp_path)] == ["gr2023.csv"]
    assert not (tmp_path / "readme.py").exists()


def test_bad_zip_gives_clear_error(tmp_path):
    with pytest.raises(ValueError, match="not a valid zip"):
        extract_csvs(b"<html>error page</html>", tmp_path, name="GR2023.zip")
