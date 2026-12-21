import os
import uuid
import requests
import contextlib
import langdetect
import urllib.request

from string import Template
from urllib.parse import urlparse, urljoin
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Optional, Type, TypedDict

from .segmentors import AbstractSegmentor, get_segmentor
from .helper_functions import fail_if_no_successes

from decide_ai_service_base.task import DecisionTask
from decide_ai_service_base.sparql_config import LANGUAGE_CODE_TO_URI, get_prefixes_for_query, GRAPHS, TASK_OPERATIONS, AGENT_TYPES, SPARQL_PREFIXES
from decide_ai_service_base.annotation import RelationExtractionAnnotation
from decide_ai_service_base.util import write_error_log, get_agent_uri
from escape_helpers import sparql_escape_uri, sparql_escape_string
from helpers import query, update, logger

PDF_PAGE_LIMIT = int(os.getenv("PDF_PAGE_LIMIT", "10"))

# OUTPUT_MODEL=eli (default): ELI Manifestation/Work/Expression per PDF, segmented into decisions by an LLM.
# OUTPUT_MODEL=oslo: no LLM; the extracted text and language are written on the document the PDF is a file of
# (?file nie:dataSource ?document; for a remote PDF without it, the PDF URL), in PUBLICATION_GRAPH, for a next step (e.g. shape-ner) to segment it
# into OSLO decisions (besluit:Besluit, a subclass of eli:Expression).
OUTPUT_MODEL = os.getenv("OUTPUT_MODEL", "eli").strip().lower()
OSLO_OUTPUT_GRAPH = os.getenv("PUBLICATION_GRAPH") or GRAPHS["expressions"]
PDF_FORMAT = "application/pdf"
# Not in the TASK_OPERATIONS of decide-ai-service-base
PDF_TO_OSLO_OPERATION = "http://lblod.data.gift/id/jobs/concept/TaskOperation/pdf-to-oslo"


def task_operation(output_model: str) -> str:
    """The task operation to handle: pdf-to-oslo for the oslo output, else pdf-to-eli."""
    if output_model == "oslo":
        return PDF_TO_OSLO_OPERATION
    return TASK_OPERATIONS["pdf_content_extraction"]


def share_uri_to_path(share_uri: str, share_root: str) -> str:
    """Map share://some/file.pdf onto the mounted share folder: {share_root}/some/file.pdf."""
    relative = share_uri[len("share://"):]
    root = os.path.abspath(share_root)
    path = os.path.abspath(os.path.join(root, relative))
    if not path.startswith(root + os.sep):
        raise ValueError(f"share:// URI outside the share folder: {share_uri}")
    return path


class PdfContentExtractionTask(DecisionTask, ABC):
    """
    Task that processes PDFs and extracts their content to generate an ELI manifestation,
    expression and work, stored in the task's output data container.
    """

    __task_type__ = task_operation(OUTPUT_MODEL)

    class PdfExtractionResult(TypedDict):
        pdf_url: str
        byte_size: int
        filename: str

    class NormalPdfResult(PdfExtractionResult):
        content: str

    class SkippedPdfResult(PdfExtractionResult):
        skipped: bool

    def __init__(self, task_uri: str):
        super().__init__(task_uri)

    def fetch_data_from_input_container(self) -> dict[str, list[str]]:
        """
        Retrieve filenames and download URLs from the task's input container,
        supporting both remote and local PDFs.

        Returns:
            Dictionary containing the lists of PDF filenames and download URLs
                Keys:
                    - "filenames": list[str]
                    - "download_urls": list[str]
        """
        q = Template(
            get_prefixes_for_query("task") +
            f"""
            SELECT ?container WHERE {{
            GRAPH <{GRAPHS["jobs"]}> {{
                $task task:inputContainer ?container .
            }}
            }}
            """
        ).substitute(task=sparql_escape_uri(self.task_uri))

        bindings = query(q, sudo=True).get("results", {}).get("bindings", [])
        if not bindings:
            return {
                "filenames": [],
                "download_urls": [],
                "documents": [],
            }

        all_filenames = []
        all_download_urls = []
        all_documents = []
        for binding in bindings:
            container_uri = binding["container"]["value"]
            if self._container_has_harvest_collection(container_uri):
                result = self._fetch_remote_files(container_uri)
            else:
                result = self._fetch_local_files(container_uri)
            all_filenames.extend(result["filenames"])
            all_download_urls.extend(result["download_urls"])
            all_documents.extend(result.get("documents", [None] * len(result["filenames"])))

        return {
            "filenames": all_filenames,
            "download_urls": all_download_urls,
            "documents": all_documents,
        }

    def _container_has_harvest_collection(self, container_uri: str) -> bool:
        """
        Private helper function to determine if the input container has
        a harvest collection (and thus if it consists of remote or local PDFs).

        Returns:
            Boolean indicating whether the input container
            has a harvest collection or not.
        """
        q = f"""
            {get_prefixes_for_query("task")}

            ASK {{
            GRAPH <{GRAPHS["data_containers"]}> {{
                <{container_uri}> task:hasHarvestingCollection ?c .
            }}
            }}
            """

        return query(q, sudo=True).get("boolean", False)

    def _fetch_remote_files(self, container_uri: str) -> dict[str, list[str]]:
        """
        Private helper function to retrieve
        the download urls, filenames and documents of remote PDFs.

        The document is the one the remote object is a file of (nie:dataSource). Without that link,
        the PDF URL itself identifies the document.

        Returns:
            Dictionary containing the lists of PDF filenames, download URLs and documents
                Keys:
                    - "filenames": list[str]
                    - "download_urls": list[str]
                    - "documents": list[str]
        """
        q = f"""
            {get_prefixes_for_query("task", "dct", "nfo", "nie", "mu")}
            SELECT ?fileUrl ?uuid ?document WHERE {{
            GRAPH <{GRAPHS["data_containers"]}> {{
                <{container_uri}> task:hasHarvestingCollection ?collection .
            }}
            GRAPH <{GRAPHS["harvest_collections"]}> {{
                ?collection dct:hasPart ?remote .
            }}
            GRAPH <{GRAPHS["remote_objects"]}> {{
                ?remote a nfo:RemoteDataObject ;
                    mu:uuid ?uuid ;
                    nie:url ?fileUrl .
                OPTIONAL {{ ?remote nie:dataSource ?document . }}
            }}
            }}
            """

        bindings = query(q, sudo=True).get("results", {}).get("bindings", [])
        if not bindings:
            raise RuntimeError(
                "No remote files found in harvesting collection")

        download_urls = [b["fileUrl"]["value"] for b in bindings]
        filenames = [b["uuid"]["value"] + ".pdf" for b in bindings]
        documents = [b.get("document", b["fileUrl"])["value"] for b in bindings]

        return {
            "filenames": filenames,
            "download_urls": download_urls,
            "documents": documents,
        }

    def _fetch_local_files(self, container_uri: str) -> dict[str, list[str]]:
        """
        Private helper function to retrieve
        the download urls and filenames of local PDFs.

        Returns:
            Dictionary containing the lists of PDF filenames and download URLs
                Keys:
                    - "filenames": list[str]
                    - "download_urls": list[str]
        """
        q = f"""
            {get_prefixes_for_query("task", "nfo", "nie", "dct")}
            SELECT ?fileName ?shareIri ?document WHERE {{
            GRAPH <{GRAPHS["data_containers"]}> {{
                <{container_uri}> task:hasFile ?file .
            }}

            GRAPH <{GRAPHS["files"]}> {{
                ?file a nfo:FileDataObject ;
                    nfo:fileName ?fileName .
                OPTIONAL {{ ?file dct:format ?format . }}
                OPTIONAL {{ ?file nie:dataSource ?document . }}

                ?shareIri a nfo:FileDataObject ;
                        nie:dataSource ?file .
            }}
            FILTER(!BOUND(?format) || STR(?format) = "{PDF_FORMAT}")
            }}
            """

        bindings = query(q, sudo=True).get("results", {}).get("bindings", [])
        if not bindings:
            # A container without PDFs (e.g. only other files) is not an error: there is nothing to do
            logger.info(f"No local PDF files found in data container {container_uri}")

        return {
            "filenames": [b["fileName"]["value"] for b in bindings],
            "download_urls": [b["shareIri"]["value"] for b in bindings],
            "documents": [b.get("document", {}).get("value") for b in bindings],
        }

    def extract_content_from_pdf(self, input: dict[str, list[str]]) -> list[NormalPdfResult | SkippedPdfResult]:
        """
        Download the PDFs and extract their content using Apache Tika.

        Args:
            input: Dictionary containing the lists of PDF filenames and download URLs
                (result of fetch_data_from_input_container)
                Expected keys:
                    - "filenames": list[str]
                    - "download_urls": list[str]

        Returns:
            List of PdfExtractionResults containing:
                - content: extracted text
                - pdf_url: original download URL
                - byte_size: size of the downloaded PDF in bytes
                - filename: local filename used to save the PDF
        """
        results = []
        errors: list[str] = []
        total = len(input["filenames"])

        documents = input.get("documents") or [None] * total
        for filename, download_url, document in zip(input["filenames"], input["download_urls"], documents):
            parsed = urlparse(download_url)

            share_root = os.environ["MOUNTED_SHARE_FOLDER"]

            if parsed.scheme == "share":
                try:
                    saved_path = share_uri_to_path(download_url, share_root)
                except ValueError as e:
                    errors.append(f"path {download_url}: {e}")
                    continue

            else:
                extract_folder = os.path.join(share_root, "extract")
                os.makedirs(extract_folder, exist_ok=True)

                saved_path = os.path.join(
                    extract_folder, os.path.basename(filename))

                try:
                    response = requests.get(
                        download_url,
                        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"},
                        stream=True
                    )
                    response.raise_for_status()
                    with open(saved_path, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                except Exception as e:
                    logger.exception(
                        f"PDF download failed for {download_url}")
                    errors.append(
                        f"download {download_url}: {type(e).__name__}: {e}")
                    continue

            if os.path.isfile(saved_path):
                try:
                    byte_size = os.path.getsize(saved_path)
                    tika_meta_url = urljoin(os.environ["APACHE_TIKA_URL"], "/meta")

                    with open(saved_path, "rb") as f:
                        meta_response = requests.put(
                            tika_meta_url,
                            data=f,
                            headers={"Accept": "application/json"},
                        )
                        meta_response.raise_for_status()
                        page_count = int(meta_response.json().get("xmpTPg:NPages", 0))

                    if page_count > PDF_PAGE_LIMIT:
                        results.append(
                            {
                                "skipped": True,
                                "pdf_url": download_url,
                                "byte_size": byte_size,
                                "filename": saved_path,
                                "document": document,
                            }
                        )
                        continue

                    with open(saved_path, "rb") as f:
                        response = requests.put(
                            os.environ["APACHE_TIKA_URL"],
                            data=f,
                            headers={"Accept": "text/plain"},
                        )
                        response.raise_for_status()
                        content = response.content.decode("utf-8")

                    results.append(
                        {
                            "content": content,
                            "pdf_url": download_url,
                            "byte_size": byte_size,
                            "filename": saved_path,
                            "document": document,
                        }
                    )
                except Exception as e:
                    logger.exception(
                        f"Tika extraction failed for {saved_path}")
                    errors.append(
                        f"tika {download_url}: {type(e).__name__}: {e}")

        fail_if_no_successes(
            label="PDF extraction",
            total=total,
            successes=len(results),
            errors=errors,
        )
        return results

    def create_eli_expression(self, decision: dict[str, str], language: str, manifestation_uri: str, expression_uuid: str, work_uri: str) -> str:
        """
        Function to create a single ELI expression from PDF content.

        Args:
            decision: Dictionary containing text and title of the decision
            language: String containing the language code of the extracted content
            manifestation_uri: URI of the manifestation that embodies this expression
            expression_uuid: Pre-generated UUID for the expression
            work_uri: URI of the ELI Work this expression realizes

        Returns:
            The created ELI expression URI
        """
        now = datetime.now(timezone.utc).astimezone(
        ).isoformat(timespec="seconds")

        expression_uri = f"{SPARQL_PREFIXES['expressions']}{expression_uuid}"

        q = Template(
            get_prefixes_for_query("mu", "eli", "epvoc", "dcterms", "xsd")
            + f"""
            INSERT DATA {{
            GRAPH <{GRAPHS["expressions"]}> {{
                $expr a eli:Expression ;
                    mu:uuid $uuid ;
                    eli:language $language ;
                    epvoc:expressionContent $content ;
                    eli:is_embodied_by $manif ;
                    eli:realizes $work ;
                    dcterms:created "$now"^^xsd:dateTime ;
                    dcterms:modified "$now"^^xsd:dateTime .
            }}
            }}
            """
        ).substitute(
            expr=sparql_escape_uri(expression_uri),
            uuid=sparql_escape_string(expression_uuid),
            language=sparql_escape_uri(LANGUAGE_CODE_TO_URI.get(language)),
            content=f"{sparql_escape_string(decision['text'])}@{language}",
            manif=sparql_escape_uri(manifestation_uri),
            work=sparql_escape_uri(work_uri),
            now=now,
        )

        update(q, sudo=True)

        return expression_uri

    def create_title_annotation(self, decision: dict[str, str], language: str, eli_expression_uri: str) -> str:
        """
        Function to create a title annotation for an ELI Expression.

        Args:
            decision: Dictionary containing text, title, title_start, and title_end of the decision
            language: String containing the language code of the extracted content
            eli_expression_uri: URI of the ELI expression for which the title annotation is created
        Returns:
            The created annotation URI
        """

        title_uri = RelationExtractionAnnotation(
            subject=eli_expression_uri,
            predicate="eli:title",
            obj=f"{sparql_escape_string(decision['title'])}@{language}",
            activity_id=self.task_uri,
            source_uri=eli_expression_uri,
            start=decision.get('title_start'),
            end=decision.get('title_end'),
            agent=get_agent_uri(),
            agent_type=AGENT_TYPES["ai_component"],
            confidence=1.0
        ).add_to_triplestore_if_not_exists()

        return title_uri

    def create_manifestation(self, byte_size: int, pdf_url: str, skipped: bool = False) -> str:
        """
        Function to create a single ELI manifestation.

        Args:
            byte_size: Size of the file in bytes.
            pdf_url: URL to the PDF.
            skipped: If True, marks the manifestation with ext:skippedDueToPageLimit.

        Returns:
            The created manifestation URI.
        """
        now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

        manifestation_uuid = str(uuid.uuid4())
        manifestation_uri = f"http://data.lblod.info/id/manifestations/{manifestation_uuid}"

        prefixes = ["eli", "epvoc", "dcterms", "xsd", "mu"] + (["ext"] if skipped else [])
        skipped_triple = "ext:skippedDueToPageLimit true ;" if skipped else ""

        q = Template(
            get_prefixes_for_query(*prefixes)
            + """
            INSERT DATA {
            GRAPH $graph {
                $manif a eli:Manifestation ;
                    mu:uuid $uuid ;
                    dcterms:created "$now"^^xsd:dateTime ;
                    dcterms:modified "$now"^^xsd:dateTime ;
                    eli:media_type "application/pdf" ;
                    epvoc:byteSize $byte_size ;
                    $skipped_triple
                    eli:is_exemplified_by $pdf_url .
                }
            }
            """
        ).substitute(
            graph=sparql_escape_uri(GRAPHS["manifestations"]),
            manif=sparql_escape_uri(manifestation_uri),
            uuid=sparql_escape_string(manifestation_uuid),
            byte_size=str(byte_size),
            skipped_triple=skipped_triple,
            pdf_url=sparql_escape_uri(pdf_url),
            now=now,
        )

        update(q, sudo=True)

        return manifestation_uri

    def create_eli_work(self, expression_uuid: str, work_uuid: str) -> str:
        """
        Function to create a single ELI expression work.

        Args:
            expression_uuid: Pre-generated UUID of the expression that realizes this work.
            work_uuid: Pre-generated UUID for the work.

        Returns:
            The created work URI.
        """
        expression_uri = f"{SPARQL_PREFIXES['expressions']}{expression_uuid}"
        work_uri = f"{SPARQL_PREFIXES['works']}{work_uuid}"

        q = Template(
            get_prefixes_for_query("eli", "mu")
            + f"""
            INSERT DATA {{
            GRAPH <{GRAPHS["works"]}> {{
                $work a eli:Work ;
                    mu:uuid $uuid ;
                    eli:is_realized_by $expr .
            }}
            }}
            """
        ).substitute(
            work=sparql_escape_uri(work_uri),
            uuid=sparql_escape_string(work_uuid),
            expr=sparql_escape_uri(expression_uri),
        )

        update(q, sudo=True)

        return work_uri

    def create_output_container(self, resource: str) -> str:
        """
        Function to create an output data container for an ELI manifestation, expression or work.

        Args:
            resource: String containing an ELI manifestation, expression or work URI

        Returns:
            String containing the URI of the output data container
        """
        container_id = str(uuid.uuid4())
        container_uri = f"http://data.lblod.info/id/data-container/{container_id}"

        q = Template(
            get_prefixes_for_query("task", "nfo", "mu") +
            f"""
            INSERT DATA {{
            GRAPH <{GRAPHS["data_containers"]}> {{
                $container a nfo:DataContainer ;
                    mu:uuid "$uuid" ;
                    task:hasResource $resource .
            }}
            }}
            """
        ).substitute(
            container=sparql_escape_uri(container_uri),
            uuid=container_id,
            resource=sparql_escape_uri(resource)
        )

        update(q, sudo=True)
        return container_uri

    def should_split_decisions(self) -> bool:
        """
        Determine whether the extracted PDF content should be split into
        multiple decisions (one ELI Expression per decision title).

        Reads the ext:splitDecisions flag with most-specific-wins precedence:
          1. the task itself,
          2. the job the task is part of (dct:isPartOf) - one-off jobs,
          3. the scheduled-job that created the job (dct:creator) - recurring
             pipelines, since the controllers do not copy custom predicates
             onto the materialised job/task but do link back via dct:creator.
        Defaults to True (split) when the flag is absent or unreadable.

        Returns:
            True if the content should be split per decision title, False to
            produce a single ELI Expression for the whole document.
        """
        q = Template(
            get_prefixes_for_query("ext", "dct") +
            """
            SELECT ?split WHERE {
              GRAPH $graph {
                VALUES ?t { $task }
                OPTIONAL { ?t ext:splitDecisions ?taskSplit . }
                OPTIONAL {
                  ?t dct:isPartOf ?job .
                  OPTIONAL { ?job ext:splitDecisions ?jobSplit . }
                  OPTIONAL {
                    ?job dct:creator ?scheduledJob .
                    ?scheduledJob ext:splitDecisions ?scheduledSplit .
                  }
                }
              }
              BIND(COALESCE(?taskSplit, ?jobSplit, ?scheduledSplit) AS ?split)
            }
            LIMIT 1
            """
        ).substitute(
            graph=sparql_escape_uri(GRAPHS["jobs"]),
            task=sparql_escape_uri(self.task_uri),
        )

        try:
            bindings = query(q, sudo=True).get(
                "results", {}).get("bindings", [])
        except Exception:
            logger.exception(
                f"Could not read ext:splitDecisions for task {self.task_uri}; "
                f"defaulting to splitting enabled")
            return True

        if not bindings or "split" not in bindings[0]:
            return True

        # mu-cl-resources stores xsd:boolean as the literal "true"/"false"
        value = bindings[0]["split"]["value"].strip().lower()
        return value not in ("false", "0")

    def split_decisions(self, text: str, segmentor: AbstractSegmentor, split_enabled: bool = True) -> list[dict[str, str]]:
        """
        Split the extracted text into individual decisions.

        Args:
            text: The full text extracted from the PDF.
            segmentor: A segmentor used to find decision titles in the text.
            split_enabled: When False, the whole document is kept as a single decision regardless of how many titles are found.
        Returns:
            A list of dictionaries, each representing an individual decision
            with "text", "title", "title_start", and "title_end" keys.
        """

        decisions = []
        segments = segmentor.segment(text)
        print(segments)
        decision_titles = [
            segment for segment in segments if segment["label"].lower() == "title"]

        if len(decision_titles) == 0:
            return [{"text": text,
                     "title": "",
                     "title_start": None,
                     "title_end": None}]

        elif not split_enabled or len(decision_titles) == 1:
            # Use the first title as that decision's title.
            first_title = min(decision_titles, key=lambda s: s["start"])
            return [{"text": text,
                     "title": first_title["text"],
                     "title_start": first_title["start"],
                     "title_end": first_title["end"]}]
        else:
            decision_titles_sorted = sorted(
                decision_titles, key=lambda s: s["start"])

            intro_text = text[:decision_titles_sorted[0]["start"]]

            for i in range(len(decision_titles_sorted)):
                current_title = decision_titles_sorted[i]
                if i < len(decision_titles_sorted) - 1:
                    next_title = decision_titles_sorted[i+1]
                    decision_end = next_title["start"]
                else:
                    decision_end = len(text)

                decision_text = intro_text + \
                    text[current_title["start"]:decision_end]

                decisions.append({
                    "text": decision_text,
                    "title": current_title["text"],
                    "title_start": len(intro_text),
                    "title_end": len(intro_text) + (current_title["end"] - current_title["start"])
                })

            return decisions

    def get_parent_job(self):
        """
        Get the URI of the job resource that is the parent of this task.

        Returns:
            The URI of the job that is this task's parent
        """
        q = Template(
            get_prefixes_for_query("dct") + f"""
            SELECT DISTINCT ?parentJob
            WHERE {{
              GRAPH $graph {{
                $task dct:isPartOf ?parentJob .
              }}
            }} LIMIT 1
            """
        ).substitute(
                graph=sparql_escape_uri(GRAPHS["jobs"]),
                task=sparql_escape_uri(self.task_uri)
            )

        bindings = query(q, sudo=True).get("results", {}).get("bindings", [])

        if not bindings:
            raise RuntimeError("No parent job found for task")

        job_uri = bindings[0]["parentJob"]["value"]
        return job_uri

    def create_target_shape(self, expression_uris: list[str]):
        """
        Create a target shape resource linked to the parent job of this task.

        Args:
            expression_uris: List of URIs for ELI Expression resources

        Returns:
            The create SHACL node shape URI
        """
        node_shape_uuid = str(uuid.uuid4())
        node_shape_uri = f"http://redpencil.data.gift/id/shapes/{node_shape_uuid}"

        parent_job = self.get_parent_job()

        safe_expression_uris = "\n".join(map(sparql_escape_uri, expression_uris))

        # TODO: Add sh prefix to configured ones
        q = Template(
            get_prefixes_for_query("mu", "ext") + f"""
                PREFIX sh: <http://www.w3.org/ns/shacl#>
                INSERT {{
                  GRAPH $graph {{
                    ?shape a sh:NodeShape ;
                           mu:uuid $uuid ;
                           sh:targetNode ?node .
                    ?job a ext:AnnotationJob ;
                         ext:shapeForTargets ?shape .
                  }}
                }} WHERE {{
                  VALUES ?job {{
                    $job
                  }}
                  VALUES ?shape {{
                    $shape
                  }}
                  VALUES ?node {{
                    $expressions
                  }}
                }}
            """
        ).substitute(
            graph=sparql_escape_uri(GRAPHS["jobs"]),
            shape=sparql_escape_uri(node_shape_uri),
            uuid=sparql_escape_string(node_shape_uuid),
            job=sparql_escape_uri(parent_job),
            expressions=safe_expression_uris
        )

        update(q, sudo=True)

        return node_shape_uri

    def process(self):
        """
        Implementation of Task's process function that
         - retrieves the data from the task's input data container
         - extracts the contents from the PDFs
         - creates an ELI expression for each PDF
         - creates the task's data output container containing the expressions
        """
        if OUTPUT_MODEL == "oslo":
            return self.process_oslo()

        input = self.fetch_data_from_input_container()

        segmentor = get_segmentor(self.task_uri, task=self)
        split_enabled = self.should_split_decisions()
        logger.info(
            f"Decision splitting {'enabled' if split_enabled else 'disabled'} "
            f"for task {self.task_uri}")

        extraction_results = self.extract_content_from_pdf(input)

        errors: list[str] = []
        successes = 0
        total = len(extraction_results)

        expression_uris: list[str] = []

        for extraction_result in extraction_results:
            pdf_url = extraction_result["pdf_url"]
            try:
                if extraction_result.get("skipped"):
                    manifestation_uri = self.create_manifestation(
                        extraction_result["byte_size"], pdf_url, skipped=True)
                    self.results_container_uris.append(
                        self.create_output_container(manifestation_uri))
                    successes += 1
                    continue

                try:
                    language = langdetect.detect(extraction_result["content"])
                except Exception as e:
                    raise RuntimeError(
                        f"Language detection failed (content length="
                        f"{len(extraction_result['content'])}): {e}"
                    ) from e

                decisions = self.split_decisions(
                    extraction_result["content"], segmentor, split_enabled)

                manifestation_uri = self.create_manifestation(
                    extraction_result["byte_size"], pdf_url)
                for decision in decisions:
                    expression_uuid = str(uuid.uuid4())
                    work_uuid = str(uuid.uuid4())
                    work_uri = self.create_eli_work(expression_uuid, work_uuid)

                    expression_uri = self.create_eli_expression(
                        decision, language, manifestation_uri, expression_uuid, work_uri)
                    expression_uris.append(expression_uri)
                    self.results_container_uris.append(
                        self.create_output_container(expression_uri))
                    self.results_container_uris.append(
                        self.create_output_container(work_uri))

                    title_uri = self.create_title_annotation(decision,
                                                             language,
                                                             expression_uri)
                    self.results_container_uris.append(
                        self.create_output_container(title_uri))

                self.results_container_uris.append(
                    self.create_output_container(manifestation_uri))
                successes += 1
            except Exception as e:
                logger.exception(f"Processing PDF {pdf_url} failed")
                error_msg = f"PDF {pdf_url} failed: {type(e).__name__}: {e}"
                errors.append(error_msg)
                # Persist per-PDF error to triplestore so the frontend can see
                # which specific PDF failed and why, even when the task as a whole succeeds
                try:
                    write_error_log(self.task_uri, error_msg)
                except Exception:
                    logger.exception(
                        f"Could not persist per-PDF error for {pdf_url}")

        if (len(expression_uris) > 0):
            self.create_target_shape(expression_uris)

        fail_if_no_successes(
            label="PDF processing",
            total=total,
            successes=successes,
            errors=errors,
        )

    def write_document_text(self, document: str, content: str, language: str) -> None:
        """
        OSLO mode: write the extracted text and language on the document, replacing what an earlier run wrote.
        """
        language_uri = LANGUAGE_CODE_TO_URI.get(language)
        language_triple = (
            f"$document eli:language {sparql_escape_uri(language_uri)} ." if language_uri else ""
        )
        q = Template(
            get_prefixes_for_query("prov", "eli")
            + """
            DELETE WHERE { GRAPH $graph { $document prov:value ?value . } };
            DELETE WHERE { GRAPH $graph { $document eli:language ?language . } };
            INSERT DATA {
              GRAPH $graph {
                $document prov:value $content .
                """ + language_triple + """
              }
            }
            """
        ).substitute(
            graph=sparql_escape_uri(OSLO_OUTPUT_GRAPH),
            document=sparql_escape_uri(document),
            content=f"{sparql_escape_string(content)}@{language}" if language else sparql_escape_string(content),
        )
        update(q, sudo=True)

    def process_oslo(self):
        """
        OSLO mode: extract the text of each input PDF with Apache Tika and write it, with its language, on the
        document the PDF is a file of. No LLM is used and nothing is split: segmenting the text into decisions is
        left to a next step. The documents are the task's output (task:hasResource).
        """
        input = self.fetch_data_from_input_container()
        if not input["filenames"]:
            logger.info(f"No PDFs in the input of task {self.task_uri}, nothing to do")
            return

        extraction_results = self.extract_content_from_pdf(input)

        errors: list[str] = []
        successes = 0
        for result in extraction_results:
            pdf_url = result["pdf_url"]
            document = result.get("document")
            try:
                if not document:
                    raise RuntimeError("the PDF file has no document (nie:dataSource) to write its text on")
                if result.get("skipped"):
                    logger.info(f"PDF {pdf_url} has more than {PDF_PAGE_LIMIT} pages, its text is not extracted")
                    successes += 1
                    continue
                content = result["content"]
                try:
                    language = langdetect.detect(content)
                except Exception:
                    language = None
                self.write_document_text(document, content, language)
                self.results_container_uris.append(self.create_output_container(document))
                successes += 1
            except Exception as e:
                logger.exception(f"Processing PDF {pdf_url} failed")
                error_msg = f"PDF {pdf_url} failed: {type(e).__name__}: {e}"
                errors.append(error_msg)
                try:
                    write_error_log(self.task_uri, error_msg)
                except Exception:
                    logger.exception(f"Could not persist per-PDF error for {pdf_url}")

        fail_if_no_successes(
            label="PDF processing",
            total=len(extraction_results),
            successes=successes,
            errors=errors,
        )
