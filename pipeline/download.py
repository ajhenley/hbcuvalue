"""Download the raw IPEDS graduation-rate files into data/raw/.

Fetches GR{Y}.zip and GR{Y}_PELL_SSL.zip for the three newest years NCES publishes (trying the
current year back to five years before) and unzips the CSVs. The College Scorecard file has to be
fetched by hand because its URL changes with each release; instructions are printed at the end.
"""
import datetime as dt
import sys
import urllib.error
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
IPEDS_URL = "https://nces.ed.gov/ipeds/datacenter/data/{name}.zip"
SCORECARD_PAGE = "https://collegescorecard.ed.gov/data/"
YEARS_WANTED = 3
LOOKBACK = 5


def fetch(url: str) -> bytes | None:
    """Body of `url`, or None when it does not return 200."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (data download)"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read() if r.status == 200 else None
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
        return None


def extract_csvs(blob: bytes, dest: Path, name: str = "download") -> list[Path]:
    """Write only the .csv members of a zip into `dest` (flat names; nothing is executed)."""
    out = []
    try:
        z = zipfile.ZipFile(BytesIO(blob))
    except zipfile.BadZipFile:
        raise ValueError(f"{name} is not a valid zip (the server may have returned an error "
                         "page); delete any partial files and try again") from None
    with z:
        for member in z.namelist():
            name = Path(member).name
            if not name.lower().endswith(".csv"):
                continue
            target = dest / name
            target.write_bytes(z.read(member))
            out.append(target)
    return out


def download_gr(raw: Path = RAW, this_year: int | None = None) -> list[int]:
    raw.mkdir(parents=True, exist_ok=True)
    this_year = this_year or dt.date.today().year
    got = []
    for year in range(this_year, this_year - LOOKBACK - 1, -1):
        if len(got) == YEARS_WANTED:
            break
        main = fetch(IPEDS_URL.format(name=f"GR{year}"))
        if main is None:
            print(f"GR{year}: not published")
            continue
        pell = fetch(IPEDS_URL.format(name=f"GR{year}_PELL_SSL"))
        if pell is None:
            print(f"GR{year}: main file found but GR{year}_PELL_SSL missing; skipping year")
            continue
        for fname, blob in ((f"GR{year}.zip", main), (f"GR{year}_PELL_SSL.zip", pell)):
            for p in extract_csvs(blob, raw, name=fname):
                print(f"  wrote {p.relative_to(raw.parent.parent)}")
        got.append(year)
    if len(got) < YEARS_WANTED:
        print(f"WARNING: only {len(got)} GR years found: {got}", file=sys.stderr)
    return got


def download_drvgr(year: int, raw: Path = RAW) -> bool:
    """IPEDS derived graduation rates (GBA6RTT) for `year`, used by build_data's validation."""
    blob = fetch(IPEDS_URL.format(name=f"DRVGR{year}"))
    if blob is None:
        print(f"DRVGR{year}: not published; build will skip validation")
        return False
    for p in extract_csvs(blob, raw, name=f"DRVGR{year}.zip"):
        print(f"  wrote {p.relative_to(raw.parent.parent)}")
    return True


def scorecard_instructions(raw: Path = RAW) -> None:
    have = sorted(raw.glob("Most-Recent-Cohorts-Institution*.csv"))
    print()
    print("College Scorecard (manual step):")
    print(f"  1. Open {SCORECARD_PAGE}")
    print('  2. Download the current "Most Recent Institution-Level Data" zip.')
    print(f"  3. Unzip Most-Recent-Cohorts-Institution*.csv into {raw}")
    print(f"  Present now: {', '.join(p.name for p in have) if have else 'none'}")


def main() -> None:
    years = download_gr()
    print(f"GR years downloaded: {sorted(years)}")
    if years:
        download_drvgr(max(years))
    scorecard_instructions()


if __name__ == "__main__":
    main()
