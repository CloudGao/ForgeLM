"""Loopback S3 backend for the DuckLake prototype."""

import io
from contextlib import closing
from pathlib import Path
from uuid import UUID

import boto3
from botocore.config import Config

from managed_objects import Lake, digest

STORE = Path(__file__).resolve().parents[3] / ".store"
BUCKET = "ducklake-test"


class RangeReader(io.RawIOBase):
    def __init__(self, client, key, size):
        self.client, self.key, self.size = client, key, size
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        if pos < 0:
            raise ValueError("Negative seek")
        self.pos = pos
        return pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        span = f"{self.pos}-{self.pos+n-1}"
        response = self.client.get_object(
            Bucket=BUCKET, Key=self.key, Range="bytes=" + span
        )
        with closing(response["Body"]) as body:
            if (
                response["ResponseMetadata"]["HTTPStatusCode"] != 206
                or response.get("ContentRange") != f"bytes {span}/{self.size}"
                or response["ContentLength"] != n
            ):
                raise OSError("Server did not honor requested range")
            data = body.read()
            if len(data) != n:
                raise OSError("Short range response")
            buf[:n] = data
            self.pos += n
            return n


class S3Lake(Lake):
    def __init__(self, catalog):
        self.client = boto3.client(
            "s3",
            endpoint_url="http://127.0.0.1:19090",
            aws_access_key_id="ducklake",
            aws_secret_access_key=(STORE / "secret").read_text().strip(),
            region_name="us-east-1",
            config=Config(
                signature_version="s3v4",
                proxies={},
                request_checksum_calculation="when_required",
                s3={"addressing_style": "path"},
            ),
        )
        self.client.head_bucket(Bucket=BUCKET)
        super().__init__(catalog)

    def __exit__(self, *exc):
        try:
            super().__exit__(*exc)
        finally:
            self.client.close()

    def _discard(self, version):
        self.client.delete_object(Bucket=BUCKET, Key=str(version))

    def _store(self, source, version):
        size = source.stat().st_size
        with source.open("rb") as stream:
            checksum = digest(stream)
        self.client.upload_file(str(source), BUCKET, str(version))
        self.pending.append(version)
        result = self.client.get_object(Bucket=BUCKET, Key=str(version))
        with closing(result["Body"]) as body:
            if result["ContentLength"] != size or digest(body) != checksum:
                raise OSError("S3 verification failed")
        return size, checksum

    def _open(self, version, size):
        return RangeReader(self.client, str(UUID(str(version))), size)
