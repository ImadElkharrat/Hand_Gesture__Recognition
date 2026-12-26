"""Select phrase recordings from the ASL Citizen ZIP without downloading it in full."""

import csv
import io
import os
import time
import zipfile
from collections import Counter
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
GLOSSES = {
    "HELLO": "Hello", "THANKYOU": "Thank You", "ILOVEYOU": "I Love You",
    "YES": "Yes", "NO": "No", "HELP": "Help",
}
ROOT = Path("data/asl_citizen")


class RemoteZip(io.RawIOBase):
    """Seekable HTTP reader for zipfile. Cache small consecutive header reads."""

    def __init__(self, url):
        self.url = url
        with urlopen(Request(url, method="HEAD"), timeout=60) as response:
            self.size = int(response.headers["Content-Length"])
        self.pos = 0
        self.start = 0
        self.cache = b""

    def seek(self, offset, whence=os.SEEK_SET):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if self.pos < 0:
            raise OSError("Seek before start of archive")
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def fetch(self, start, end):
        last = end - 1
        request = Request(self.url, headers={"Range": f"bytes={start}-{last}"})
        for attempt in range(4):
            try:
                with urlopen(request, timeout=90) as response:
                    expected = f"bytes {start}-{last}/{self.size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("Server did not honor the requested byte range")
                    data = response.read()
                    if len(data) != end - start:
                        raise OSError("Incomplete range download")
                break
            except (OSError, HTTPException):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        self.start, self.cache = start, data

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.pos + size)
        if end <= self.pos:
            return b""
        if not (self.start <= self.pos and end <= self.start + len(self.cache)):
            self.fetch(self.pos, min(self.size, max(end, self.pos + 65536)))
        data = self.cache[self.pos - self.start:end - self.start]
        self.pos = end
        return data


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    remote = RemoteZip(URL)
    with zipfile.ZipFile(remote) as archive:
        for split in ("train", "val", "test"):
            table = archive.read(f"ASL_Citizen/splits/{split}.csv").decode("utf-8-sig")
            for row in csv.DictReader(io.StringIO(table)):
                if row["Gloss"] not in GLOSSES:
                    continue
                name = row["Video file"]
                if Path(name).name != name or not name.lower().endswith(".mp4"):
                    raise ValueError(f"Unexpected video filename: {name!r}")
                relative = Path(split, name)
                dest = ROOT / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                member = archive.getinfo(f"ASL_Citizen/videos/{name}")
                if not dest.exists() or dest.stat().st_size != member.file_size:
                    # Fetch header and payload in one round trip.
                    start = member.header_offset
                    remote.fetch(start, min(remote.size, start + member.compress_size + 1024))
                    payload = archive.read(member)  # zipfile verifies the CRC
                    with NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as temp:
                        temp.write(payload)
                    Path(temp.name).replace(dest)
                rows.append((split, row["Participant ID"], GLOSSES[row["Gloss"]], relative.as_posix()))
                if len(rows) % 20 == 0:
                    print(f"Prepared {len(rows)} clips", flush=True)
    with NamedTemporaryFile(mode="w", dir=ROOT, newline="", encoding="utf-8", delete=False) as out:
        writer = csv.writer(out)
        writer.writerow(["split", "signer", "label", "clip"])
        writer.writerows(rows)
    Path(out.name).replace(ROOT / "manifest.csv")
    print(Counter(row[0] for row in rows))


if __name__ == "__main__":
    main()
