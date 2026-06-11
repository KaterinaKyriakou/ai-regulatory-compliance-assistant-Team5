from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import os
import requests
from abc import ABC, abstractmethod


@dataclass
class EurLexDocument(ABC):
    name: str
    celex_id: str

class Downloader(ABC):
    def __init__(self, output_dir: str | Path = "data/ingest") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.failures: list[dict[str, object]] = []

    @abstractmethod
    def download_all(self) -> list[dict[str, object]]:
        pass

class EurLexDownloader(Downloader):
    URLS = {
        ".xml": "https://eur-lex.europa.eu/legal-content/EN/TXT/XML/?uri=CELEX:{celex_id}",
        ".html": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:{celex_id}",
        ".pdf": "https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:{celex_id}",
    }

    FORMAT_PRIORITY = [".pdf", ".html", ".xml", ]

    def download_all(
        self,
        documents: list[EurLexDocument] | None = None,
    ) -> list[dict[str, object]]:

        if documents is None:
            documents = [
                EurLexDocument("gdpr", "32016R0679"),
                EurLexDocument("dora", "32022R2554"),
                EurLexDocument("psd2", "32015L2366"),
                EurLexDocument("mifid_ii", "32014L0065"),
                EurLexDocument("amld5", "32018L0843"),
                EurLexDocument("crr", "32013R0575"),
                EurLexDocument("crd_iv", "32013L0036"),
                EurLexDocument("ai_act", "32024R1689"),
            ]

        downloaded: list[dict[str, object]] = []

        for document in documents:
            result = self.download_one(document)

            if result is not None:
                downloaded.append(result)

        return downloaded

    def download_one(self, document: EurLexDocument) -> dict[str, object] | None:

        for suffix in self.FORMAT_PRIORITY:
            url = self.URLS[suffix].format(celex_id=document.celex_id)
            filename = f"{document.name}{suffix}"
            file_path = self.output_dir / filename

            try:
                response = requests.get(
                    url,
                    timeout=30,
                    headers={"User-Agent": "AI-Regulatory-Assistant/1.0"},
                )

                if not response.ok:
                    self.failures.append(
                        {
                            "document_name": document.name,
                            "celex_id": document.celex_id,
                            "format": suffix,
                            "source_url": url,
                            "status_code": response.status_code,
                            "error": response.reason,
                        }
                    )
                    continue

                file_path.write_bytes(response.content)

                return {
                    "metadata": {
                        "source": {
                            "source_file": filename,
                            "source_system": "EUR-Lex",
                            "source_url": url,
                            "celex_id": document.celex_id,
                        },
                        "document": {
                            "title": document.name,
                            "issuing_authority": None,
                            "publication_date": None,
                        },
                        "pipeline": {
                            "format": suffix,
                            "download_timestamp": datetime.now(timezone.utc),
                            "file_size": os.path.getsize(file_path),
                            "content_hash": self._hash_file(file_path),
                        },
                    },
                }

            except requests.RequestException as exc:
                self.failures.append(
                    {
                        "document_name": document.name,
                        "celex_id": document.celex_id,
                        "format": suffix,
                        "source_url": url,
                        "error": str(exc),
                    }
                )

        return None

    def _hash_file(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

class DownloadManager:
    def __init__(self, output_dir: str | Path = "data/ingest", downloaders: list[Downloader] | None = None) -> None:
        self.downloaders = downloaders or [
            EurLexDownloader(output_dir=output_dir),
        ]

    def load(self) -> list[dict[str, object]]:
        all_downloaded = []
        for downloader in self.downloaders:
            downloaded = downloader.download_all()
            all_downloaded.extend(downloaded)
        return all_downloaded

if __name__ == "__main__":
    manager = DownloadManager(output_dir="data/ingest")
    results = manager.load()
    print(f"Downloaded {len(results)} documents with {len(manager.downloaders[0].failures)} failures.")
