# decide-pdf-content-extraction
This service allows to extract the content from remote or local PDfs. For remote PDFs, there is an extra step in which they are first downloaded before they are processed. Furthermore, the service can process multiple PDFs in one go.

## Set-up
1. Add the service to your Semantic.Works application in the `docker-compose.yml`:

```
pdf-content:
    image: semanticai/pdf-content-service:0.0.12
    environment:
      SEGMENTATION__LLM__API_KEY: "SECRET"
      APACHE_TIKA_URL: "http://apache-tika:9998/tika"
      JOB_GRAPH: http://mu.semte.ch/graphs/harvesting
      DATA_CONTAINER_GRAPH: http://mu.semte.ch/graphs/harvesting
      HARVEST_COLLECTIONS_GRAPH: http://mu.semte.ch/graphs/harvesting
      REMOTE_OBJECT_GRAPH: http://mu.semte.ch/graphs/harvesting
      FILES_GRAPH: http://mu.semte.ch/graphs/harvesting
      EXPRESSIONS_GRAPH: http://mu.semte.ch/graphs/public/pdf
      WORKS_GRAPH: http://mu.semte.ch/graphs/public/pdf
      MANIFESTATIONS_GRAPH: http://mu.semte.ch/graphs/public/pdf
      AI_GRAPH: http://mu.semte.ch/graphs/public/pdf
      PUBLICATION_GRAPH: http://mu.semte.ch/graphs/public/pdf
      MOUNTED_SHARE_FOLDER: "/mnt/share"
      CONFIG_ENV_VARS: APACHE_TIKA_URL,MOUNTED_SHARE_FOLDER,JOB_GRAPH,DATA_CONTAINER_GRAPH,HARVEST_COLLECTIONS_GRAPH,REMOTE_OBJECT_GRAPH,FILES_GRAPH,EXPRESSIONS_GRAPH,WORKS_GRAPH,MANIFESTATIONS_GRAPH,AI_GRAPH,PUBLICATION_GRAPH,OUTPUT_MODEL,PDF_PAGE_LIMIT
    volumes:
      - ./data/files:/mnt/share
```



2. Mount the folder data/files in the lblod/app-decide repo as a volume and add the mounted path as the environment variable 'MOUNTED_SHARE_FOLDER'. This is the location where the local PDFs must be stored, whereas the remote PDFs will be saved in the folder 'extract' at that location.

3. Set the graphs the service reads from and writes to, see [Environment Variables](#environment-variables). Each graph has its own variable; use the same value to combine them in a single graph.

## Configuration

The service uses a `config.json` file for segmentation settings. The `segmentation.llm` section controls which LLM segments PDF content into structured decisions. LLM calls are routed through [LangChain](https://python.langchain.com)'s `init_chat_model`, so the provider is chosen explicitly via the `provider` field (rather than inferred from the endpoint).

### Segmentation examples

#### Mistral AI (default, ships out of the box)

```json
{
  "segmentation": {
    "llm": {
      "provider": "mistralai",
      "model_name": "mistral-large-2512",
      "base_url": "https://api.mistral.ai/v1",
      "temperature": 0.1
    },
    "max_new_tokens": 250000,
    "text_limit_chars": 1000000
  }
}
```

- `provider`: `mistralai` (uses the bundled `langchain-mistralai` package)
- `base_url`: `https://api.mistral.ai/v1`
- API key: provide via the `SEGMENTATION__LLM__API_KEY` environment variable (preferred), or an `api_key` field under `llm`

#### Azure OpenAI (requires an extra package)

> **⚠️ Not bundled:** Azure OpenAI needs the `langchain-openai` integration package, which is **not** in this service's `requirements.txt`. You must add `langchain-openai` to `requirements.txt` and rebuild the image before this provider will work.

```json
{
  "segmentation": {
    "llm": {
      "provider": "azure_openai",
      "model_name": "your-azure-deployment-name",
      "base_url": "https://YOUR_RESOURCE.openai.azure.com/",
      "temperature": 0.0
    },
    "max_new_tokens": 128000,
    "text_limit_chars": 100000
  }
}
```

- `provider`: `azure_openai`
- `model_name`: your Azure **deployment** name
- `base_url`: your Azure OpenAI resource URL (must contain `azure.com`)
- API key: supplied via `SEGMENTATION__LLM__API_KEY`
- Depending on your Azure setup you may also need to supply an API version to `init_chat_model` (e.g. via the `OPENAI_API_VERSION` environment variable)

> **Other providers (Ollama, OpenAI, …):** LangChain supports these too, but only `langchain-mistralai` is bundled in this service's `requirements.txt`. To use another provider, add its integration package (e.g. `langchain-ollama`, `langchain-openai`) to `requirements.txt`, then set `provider` accordingly (e.g. `"ollama"`, `"openai"`) with the matching `model_name`/`base_url`.

### Configuration reference

`segmentation.llm.*`:

| Field | Type | Default | Description |
|---|---|---|---|
| `provider` | string | `"mistralai"` | LangChain provider name (`mistralai`, `ollama`, `openai`, …) |
| `model_name` | string | `"mistral-large-2512"` | Model name for the provider |
| `api_key` | string \| null | `null` | API key (preferably supplied via `SEGMENTATION__LLM__API_KEY`) |
| `base_url` | string \| null | `null` | Base URL of the LLM endpoint |
| `temperature` | float | `0.0` | Generation temperature |
| `max_retries` | int | `3` | Retry attempts on LLM failure |
| `retry_delay` | float | `15.0` | Seconds between retries |

`segmentation.*`:

| Field | Type | Default | Description |
|---|---|---|---|
| `max_new_tokens` | int | `26000` | Max output tokens (must be >= `text_limit_chars / 4`) |
| `text_limit_chars` | int | `100000` | Max input characters sent to the LLM (longer documents are truncated) |

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `APACHE_TIKA_URL` | none, required | Apache Tika endpoint, e.g. `http://apache-tika:9998/tika` |
| `MOUNTED_SHARE_FOLDER` | none, required | Path where the shared files folder is mounted, e.g. `/mnt/share` |
| `JOB_GRAPH` | `http://mu.semte.ch/graphs/jobs` | Input: jobs and tasks |
| `DATA_CONTAINER_GRAPH` | `http://mu.semte.ch/graphs/data-containers` | Input and results containers |
| `HARVEST_COLLECTIONS_GRAPH` | `http://mu.semte.ch/graphs/harvest-collections` | Input: harvesting collections (remote PDFs) |
| `REMOTE_OBJECT_GRAPH` | `http://mu.semte.ch/graphs/remote-objects` | Input: remote data objects (remote PDFs) |
| `FILES_GRAPH` | `http://mu.semte.ch/graphs/files` | Input: files (local PDFs) |
| `EXPRESSIONS_GRAPH` | `http://mu.semte.ch/graphs/expressions` | `eli` output: Expressions |
| `WORKS_GRAPH` | `http://mu.semte.ch/graphs/works` | `eli` output: Works |
| `MANIFESTATIONS_GRAPH` | `http://mu.semte.ch/graphs/manifestations` | `eli` output: Manifestations |
| `AI_GRAPH` | `http://mu.semte.ch/graphs/ai` | `eli` output: title annotations |
| `PUBLICATION_GRAPH` | the value of `EXPRESSIONS_GRAPH` | `oslo` output: text and language |
| `OUTPUT_MODEL` | `eli` | What is written to the triple store: `eli` or `oslo`, see [Output](#output) |
| `PDF_PAGE_LIMIT` | `10` | PDFs with more pages are not extracted (counted as skipped, not as failed) |
| `CONFIG_ENV_VARS` | none | Comma-separated names of the environment variables to store in the triple store as the agent's configuration. Names that are not set are skipped. Do not list secrets such as `SEGMENTATION__LLM__API_KEY` |
| `CONFIG_PATHS` | none | Comma-separated absolute container paths of files or folders to store as the agent's configuration, e.g. `/config/config.json`. The service does not start if a path is relative or a file is missing |
| `SEGMENTATION__LLM__API_KEY` | none | API key of the LLM provider. Not needed for `OUTPUT_MODEL=oslo` |
| `SEGMENTATION__LLM__PROVIDER` | from `config.json` | LangChain provider name, e.g. `mistralai` |
| `SEGMENTATION__LLM__MODEL_NAME` | from `config.json` | Model name, e.g. `mistral-large-2512` |
| `SEGMENTATION__LLM__BASE_URL` | from `config.json` | Base URL of the LLM endpoint, e.g. `https://api.mistral.ai/v1` |

The other `segmentation` fields from the configuration reference can be overridden in the same way: use the `SEGMENTATION__` prefix, with `__` (double underscore) for nesting.

## Output

`OUTPUT_MODEL` selects what the service writes to the triple store: `eli` or `oslo`. Both extract the text of each PDF with Apache Tika and detect its language.

It also selects which tasks the service handles: `task:operation <http://lblod.data.gift/id/jobs/concept/TaskOperation/pdf-to-eli>` for `eli`, `…/TaskOperation/pdf-to-oslo` for `oslo`.

Local files are processed if their `dct:format` is `"application/pdf"` or if they have no `dct:format` at all. Only files that explicitly state a different format are ignored. A task whose data container holds no PDFs succeeds without doing anything. `share://x` file URIs are read from `{MOUNTED_SHARE_FOLDER}/x`.

### `eli` (default)

For a ready-made ELI structure per decision. An LLM finds the decision titles in the text, and the PDF is split into one decision per title. This requires `SEGMENTATION__LLM__API_KEY`.

**Input:** remote PDFs (`task:hasHarvestingCollection`) or local PDFs (`task:hasFile`).

**Output:** one Manifestation per PDF, and one Work and Expression per decision:

```
<manifestation> a eli:Manifestation ;
                eli:media_type "application/pdf" ;
                epvoc:byteSize 12345 ;
                eli:is_exemplified_by <pdf-url> .

<work> a eli:Work ;
       eli:is_realized_by <expression> .

<expression> a eli:Expression ;
             epvoc:expressionContent "…decision text…"@nl ;
             eli:language <http://publications.europa.eu/resource/authority/language/NLD> ;
             eli:realizes <work> ;
             eli:is_embodied_by <manifestation> .
```

The title of each decision is stored as an annotation (`eli:title`) on its Expression. The parent job is also linked (`ext:shapeForTargets`) to a `sh:NodeShape` that targets all created Expressions.

To keep each PDF as a single Expression, set `ext:splitDecisions false` on the task, its job or the scheduled job that created it. The most specific value wins.

**Results container:** `task:hasResource` for each Manifestation, Work, Expression and title annotation.

**PDFs over `PDF_PAGE_LIMIT`:** only a Manifestation is created, with `ext:skippedDueToPageLimit true`.

### `oslo`

For pipelines that segment the text in a later step (for example with the shape-based entity extractor [shape-ner-service](https://github.com/semantic-ai/shape-ner-service)). No LLM is used, so `SEGMENTATION__LLM__API_KEY` is not needed.

**Input:** remote PDFs (`task:hasHarvestingCollection`) or local PDFs (`task:hasFile`). The text is written on the document the PDF belongs to:

- Remote PDFs: the `<document>` in `nie:dataSource <document>` on the `nfo:RemoteDataObject`. Without that link, the PDF URL (`nie:url`) is used as the document.
- Local PDFs: the `<document>` in `nie:dataSource <document>` on the mu-file logical file. PDFs without that link are reported as failed.

**Output:** the full text and language on the document, replacing earlier values in `PUBLICATION_GRAPH`:

```
<document> prov:value "…full text…"@nl ;
           eli:language <http://publications.europa.eu/resource/authority/language/NLD> .
```

**Results container:** `task:hasResource <document>` for each extracted PDF.

**PDFs over `PDF_PAGE_LIMIT`:** nothing is written, the PDF is only mentioned in the logs.

## Running
Run the container using
```
docker compose up -d # run without -d flag when you don't want to run it in the background
```

### Example 1 - remote file
Open your local SPARQL query editor (by default configured to run on http://localhost:8890/sparql as set by lblod/app-decide), and run the following query to create a Task to extract the content from a remote PDF:
```
PREFIX adms: <http://www.w3.org/ns/adms#>
PREFIX task: <http://redpencil.data.gift/vocabularies/tasks/>
PREFIX dct:  <http://purl.org/dc/terms/>
PREFIX xsd:  <http://www.w3.org/2001/XMLSchema#>
PREFIX nfo:  <http://www.semanticdesktop.org/ontologies/2007/03/22/nfo#>
PREFIX nie:  <http://www.semanticdesktop.org/ontologies/2007/01/19/nie#>
PREFIX mu:   <http://mu.semte.ch/vocabularies/core/>

INSERT DATA {

  GRAPH <http://mu.semte.ch/graphs/harvesting> {
    <http://data.lblod.info/id/tasks/demo-pdf-remote>
      a task:Task ;
      mu:uuid "demo-pdf-remote" ;
      adms:status <http://redpencil.data.gift/id/concept/JobStatus/scheduled> ;
      task:operation <http://lblod.data.gift/id/jobs/concept/TaskOperation/pdf-to-eli> ;
      task:inputContainer <http://data.lblod.info/id/data-container/demo-remote> ;
      dct:created "2025-10-31T09:00:00Z"^^xsd:dateTime .
  }

  GRAPH <http://mu.semte.ch/graphs/harvesting> {
    <http://data.lblod.info/id/data-container/demo-remote>
      a nfo:DataContainer ;
      mu:uuid "demo-remote" ;
      task:hasHarvestingCollection
        <http://lblod.data.gift/id/harvest-collections/demo-collection> .
  }

  GRAPH <http://mu.semte.ch/graphs/harvesting> {
    <http://lblod.data.gift/id/harvest-collections/demo-collection>
      a <http://lblod.data.gift/vocabularies/harvesting/HarvestingCollection> ;
      mu:uuid "demo-collection" ;
      dct:hasPart <http://lblod.data.gift/id/remote-data-objects/demo-pdf-1> ,
                  <http://lblod.data.gift/id/remote-data-objects/demo-pdf-2> .
  }

  GRAPH <http://mu.semte.ch/graphs/harvesting> {
    <http://lblod.data.gift/id/remote-data-objects/demo-pdf-1>
      a nfo:RemoteDataObject ;
      mu:uuid "demo-pdf-1" ;
      nie:url <https://lblod.ronse.be/LBLODWeb/Home/Overzicht/a1d87454f6a04638716e20a4336bb5783a2127af73425591f1b6fb48ac1b14cf/GetPublication/?filename=Agenda_Gemeenteraad_20-11-2023_Agenda.pdf> .

    <http://lblod.data.gift/id/remote-data-objects/demo-pdf-2>
      a nfo:RemoteDataObject ;
      mu:uuid "demo-pdf-2" ;
      nie:url <https://lblod.zele.be/LBLODWeb/Home/Overzicht/8588d296ef5c88d56105c79706a1ff64aa495d415a1b05a593e91e768e94dba8/GetPublication/?filename=BesluitenLijstUitspraak_Vast%20bureau_03-01-2022_Besluitenlijst.pdf> .
  }
}
```
**Note that the query contains multiple PDF.**

Trigger this task using
```
curl -X POST http://localhost:8080/delta \
  -H "Content-Type: application/json" \
  -d '[
    {
      "inserts": [
        {
          "subject": { "type": "uri", "value": "http://data.lblod.info/id/tasks/demo-pdf-remote" },
          "predicate": { "type": "uri", "value": "http://www.w3.org/ns/adms#status" },
          "object": { "type": "uri", "value": "http://redpencil.data.gift/id/concept/JobStatus/scheduled" },
          "graph": { "type": "uri", "value": "http://mu.semte.ch/graphs/harvesting" }
        }
      ],
      "deletes": []
    }
  ]'
```
The PDFs will be stored in the 'MOUNTED_SHARE_FOLDER', and the results will be stored in the triple store hosted by lblod/app-decide container, as described in [Output](#output).

### Example 2 - local file
Open your local SPARQL query editor (by default configured to run on http://localhost:8890/sparql as set by lblod/app-decide), and run the following query to create a Task to extract the content from a local PDF:

```
PREFIX adms: <http://www.w3.org/ns/adms#>
PREFIX task: <http://redpencil.data.gift/vocabularies/tasks/>
PREFIX dct:  <http://purl.org/dc/terms/>
PREFIX xsd:  <http://www.w3.org/2001/XMLSchema#>
PREFIX nfo:  <http://www.semanticdesktop.org/ontologies/2007/03/22/nfo#>
PREFIX nie:  <http://www.semanticdesktop.org/ontologies/2007/01/19/nie#>
PREFIX mu:   <http://mu.semte.ch/vocabularies/core/>

INSERT DATA {

  GRAPH <http://mu.semte.ch/graphs/harvesting> {
    <http://data.lblod.info/id/tasks/demo-pdf-local>
      a task:Task ;
      mu:uuid "demo-pdf-local" ;
      adms:status <http://redpencil.data.gift/id/concept/JobStatus/scheduled> ;
      task:operation <http://lblod.data.gift/id/jobs/concept/TaskOperation/pdf-to-eli> ;
      task:inputContainer <http://data.lblod.info/id/data-container/demo-local> ;
      dct:created "2025-10-31T09:00:00Z"^^xsd:dateTime .
  }

  GRAPH <http://mu.semte.ch/graphs/harvesting> {
    <http://data.lblod.info/id/data-container/demo-local>
      a nfo:DataContainer ;
      mu:uuid "demo-local" ;
      task:hasFile <http://data.lblod.info/id/files/demo-pdf-3> .
  }

  GRAPH <http://mu.semte.ch/graphs/harvesting> {
    <http://data.lblod.info/id/files/demo-pdf-3>
      a nfo:FileDataObject ;
      mu:uuid "demo-pdf-3" ;
      nfo:fileName "Vast_Bureau_Besluitenlijst_05-01-2022.pdf" ;
      dct:format "application/pdf" .
  }

  GRAPH <http://mu.semte.ch/graphs/harvesting> {
    <share://extract/Vast_Bureau_Besluitenlijst_05-01-2022.pdf>
      a nfo:FileDataObject ;
      nie:dataSource <http://data.lblod.info/id/files/demo-pdf-3> ;
      nfo:fileName "Vast_Bureau_Besluitenlijst_05-01-2022.pdf" .
  }
}
```
**Make sure that the mentioned file is present in the 'MOUNTED_SHARE_FOLDER'.**

Trigger this task using
```
curl -X POST http://localhost:8080/delta \
  -H "Content-Type: application/json" \
  -d '[
    {
      "inserts": [
        {
          "subject": { "type": "uri", "value": "http://data.lblod.info/id/tasks/demo-pdf-local" },
          "predicate": { "type": "uri", "value": "http://www.w3.org/ns/adms#status" },
          "object": { "type": "uri", "value": "http://redpencil.data.gift/id/concept/JobStatus/scheduled" },
          "graph": { "type": "uri", "value": "http://mu.semte.ch/graphs/harvesting" }
        }
      ],
      "deletes": []
    }
  ]'
```
The results will be stored in the triple store hosted by lblod/app-decide container, as described for `eli` in [Output](#output). To run this example with `OUTPUT_MODEL=oslo`, also add `nie:dataSource <document>` to the file `demo-pdf-3`.

### SPARQL queries to verify the process

#### Tasks, files and output containers
Check the tasks after inserting them (including data output containers):
```
PREFIX adms: <http://www.w3.org/ns/adms#>
PREFIX task: <http://redpencil.data.gift/vocabularies/tasks/>

SELECT ?task ?status ?operation ?resultsContainer
WHERE {
  GRAPH <http://mu.semte.ch/graphs/harvesting> {
    ?task a task:Task ;
          adms:status ?status ;
          task:operation ?operation .

    OPTIONAL { ?task task:resultsContainer ?resultsContainer . }
  }
}
ORDER BY ?task
```

Check the files to be processed:
```
PREFIX task: <http://redpencil.data.gift/vocabularies/tasks/>
PREFIX dct:  <http://purl.org/dc/terms/>
PREFIX nfo:  <http://www.semanticdesktop.org/ontologies/2007/03/22/nfo#>
PREFIX nie:  <http://www.semanticdesktop.org/ontologies/2007/01/19/nie#>

SELECT ?container ?file ?fileUrl ?fileLocation
WHERE {
  {
    GRAPH <http://mu.semte.ch/graphs/harvesting> {
      ?container a nfo:DataContainer ;
                 task:hasFile ?file .
    }

    GRAPH <http://mu.semte.ch/graphs/harvesting> {
      ?file a nfo:FileDataObject .
      OPTIONAL {
        ?fileLocation a nfo:FileDataObject ;
                      nie:dataSource ?file .
      }
    }
  }
  UNION
  {
    # --- Remote file case (your second query) ---
    GRAPH <http://mu.semte.ch/graphs/harvesting> {
      ?container a nfo:DataContainer ;
                 task:hasHarvestingCollection ?collection .
    }

    GRAPH <http://mu.semte.ch/graphs/harvesting> {
      ?collection dct:hasPart ?file .
    }

    GRAPH <http://mu.semte.ch/graphs/harvesting> {
      ?file a nfo:RemoteDataObject ;
            nie:url ?fileUrl .
    }
  }
}
ORDER BY ?fileLocation
```

Check the created data output containers:
```
PREFIX task: <http://redpencil.data.gift/vocabularies/tasks/>
PREFIX nfo:  <http://www.semanticdesktop.org/ontologies/2007/03/22/nfo#>
PREFIX mu:   <http://mu.semte.ch/vocabularies/core/>

SELECT ?container ?resource
WHERE {
  GRAPH <http://mu.semte.ch/graphs/harvesting> {
    ?container a nfo:DataContainer ;
               task:hasResource ?resource .
  }
}
ORDER BY ?resource
```

#### `eli` output
Check the created ELI manifestations:
```
PREFIX eli:   <http://data.europa.eu/eli/ontology#>
PREFIX epvoc:<https://data.europarl.europa.eu/def/epvoc#>
PREFIX dct:   <http://purl.org/dc/terms/>
PREFIX mu:    <http://mu.semte.ch/vocabularies/core/>

SELECT ?manifestation ?uuid ?mediaType ?byteSize ?pdfUrl ?created ?modified
WHERE {
  GRAPH <http://mu.semte.ch/graphs/public/pdf> {
    ?manifestation a eli:Manifestation ;
                   mu:uuid ?uuid ;
                   eli:media_type ?mediaType ;
                   epvoc:byteSize ?byteSize ;
                   eli:is_exemplified_by ?pdfUrl ;
                   dct:created ?created ;
                   dct:modified ?modified .
  }
}
ORDER BY DESC(?created)
```

Check the created ELI expressions:
```
PREFIX eli:   <http://data.europa.eu/eli/ontology#>
PREFIX epvoc:<https://data.europarl.europa.eu/def/epvoc#>
PREFIX dct:   <http://purl.org/dc/terms/>

SELECT ?expr ?content ?created ?modified
WHERE {
  GRAPH <http://mu.semte.ch/graphs/public/pdf> {
    ?expr a eli:Expression ;
          epvoc:expressionContent ?content ;
          dct:created ?created ;
          dct:modified ?modified .
  }
}
ORDER BY DESC(?created)
```

Check the created ELI works:
```
PREFIX eli: <http://data.europa.eu/eli/ontology#>
PREFIX mu:  <http://mu.semte.ch/vocabularies/core/>

SELECT ?work ?uuid ?expression
WHERE {
  GRAPH <http://mu.semte.ch/graphs/public/pdf> {
    ?work a eli:Work ;
          mu:uuid ?uuid ;
          eli:is_realized_by ?expression .
  }
}
```

#### `oslo` output
Check the text and language of the documents:
```
PREFIX eli:  <http://data.europa.eu/eli/ontology#>
PREFIX prov: <http://www.w3.org/ns/prov#>

SELECT ?document ?text ?language
WHERE {
  GRAPH <http://mu.semte.ch/graphs/public/pdf> {
    ?document prov:value ?text .
    OPTIONAL { ?document eli:language ?language . }
  }
}
```
