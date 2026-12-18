# aperturedb-applications
Public repo for tutorials and applications using ApertureDB. The notebooks are
published at [docs.aperturedata.io](https://docs.aperturedata.io).

| Path | Contents |
| --- | --- |
| `notebooks/QuickStart.ipynb`, `notebooks/simple`, `notebooks/ingestion`, `notebooks/query_languages` | Cookbook tutorials |
| `notebooks/semantic_search` | Semantic search and RAG with LangChain |
| `images`, `images.adb.csv`, `ingredients.csv`, `notebooks/simple/data` | Cookbook dataset |
| `scripts` | Cookbook dataset loaders |
| `tests` | Notebook checks |

## Cookbook dataset

The Cookbook dataset contains food images, a cooking video, and recipe metadata.
Notebooks download its files from this repository at the `0.3.0` tag and verify
them by SHA-256 where noted. Changing a data file requires a new tag in those
URLs.

## Versioning

The root `VERSION` file contains the release version in `MAJOR.MINOR.PATCH`
format. Bump it before merging a new docs-content release into `main`.
On `main`, the docs-content workflow creates the matching Git tag, publishes
an image tagged `<VERSION>`, and sends that same tag to infra to update the
develop component pin. Reruns reuse a Git tag only when it points to the same
commit; an existing tag on another commit requires a version bump.
The release version is embedded in the image for GitHub source and Colab links.
Develop and pull request builds validate the image without publishing it.

Before a release, run `python3 scripts/sync_sdk_requirements.py` from this
repository. It reads the three-part SDK version (`X.Y.Z`) from
`../aperturedb-python/VERSION`. Use `--sdk-source PATH` to select another SDK
`VERSION` file. Commit any changes to the README and notebooks. Before tagging,
the release workflow checks the requirements against the root `VERSION` file
on the SDK's `main` branch.

## Server compatibility

The Cookbook notebooks install `aperturedb>=1.0.3,<2`. The semantic search notebooks
install `aperturedb[langchain]>=1.0.3,<2`. All install from PyPI for use with
ApertureDB server 1.0. Upgrade existing SDK installations before running Regions
so the installed client provides `aperturedb.Polygons.region_iou`. Restart the
kernel if it already imported an older client.

Media additions use explicit application classes. Descriptor search spaces use
descriptor classes with native vector indexes.

## Existing data and generated files

These applications target server 1.0. Updating code does not rename stored
application classes. Inspect `GetSchema` (`nodes` and `edges`) before reusing an
existing database: converted built-in categories have names such as `Image`,
`Video` and `Blob`, while these examples use explicit application classes. On a
dedicated application database, use the native `RenameClass` command to align
those categories with the configured names, or reingest through the updated
loaders. Shared databases need an application-specific export/reingestion plan.
Regenerate connection CSVs and cached identifiers against the native schema.

## Notebook checks

Both checks need an empty, disposable local server 1.0 instance.

Run all 23 Cookbook notebooks:

```bash
python -m pip install --upgrade 'aperturedb>=1.0.3,<2'
python -m pip install ipython pandas pillow requests rdflib pypdf
python tests/run_notebooks.py --port 55555
```

You can select notebooks by name, set `APERTUREDB_JSON` instead of `--port`, and
keep cell logs with `--log-dir`. The runner executes the notebook queries and
cleanup cells unchanged, maps downloads to tracked files, and replaces embedding
providers with deterministic vectors. It downloads no model weights or network
assets and checks query compatibility rather than model relevance. PDF extraction
uses pypdf; `--pdf-text-fixture PATH` can instead supply text extracted locally
from the tracked ButterChicken.pdf fixture.

Check the semantic search notebooks: install the SDK LangChain extra and pytest,
then set `APERTUREDB_TEST_PORT` to the server's port and run
`python -m pytest tests`. The checks execute each notebook's real store
constructor and metadata previews with deterministic local embeddings; no LLM,
Cohere or crawler requests are made.
