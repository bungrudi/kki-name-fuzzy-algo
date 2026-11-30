# Name Match Lab

Compare verified names and bank account names using rule-based scoring, the original Euclidean score, and ten embedding models selected for Indonesian language coverage.

## Open the standalone page

Open `index.html` in a browser. The examples table and benchmark results work offline. The table includes 35 original examples and 150 labeled synthetic Indonesian personal-name pairs. It shows distances for 184 pairs and marks the masked-name example as unavailable. The rule-based comparisons also work with names you enter.

Each model column shows a score out of 100 and the raw Euclidean distance between unit-normalized embeddings. The score is `100 × (1 − distance / 2)`, so higher scores mean closer vectors within a model. The original Euclidean method uses a weighted comparison of unmatched words, spelling edits, and word order.

The benchmark summary reports ROC AUC on the same 150 pairs for each model and both existing baselines. For the original Euclidean method it uses the raw distance. Higher ROC AUC means the method more often ranked a same-person variant ahead of a different-person pair. The median distances show how the two label groups compare within each model.

The synthetic benchmark has 75 same-person variants and 75 different-person pairs. Same-person variants cover typos, alternate spellings, reordered words, omissions, and initials. Different-person pairs include similar spellings, shared words, colliding initials, and unrelated names. The labels describe how the pairs were generated. The results describe this synthetic set and are for comparing scoring methods.

## Run embeddings on names you enter

Use Python 3.11 and install the CPU dependencies from the project directory.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
.venv/bin/python embeddings.py serve
```

Open the local runner, enter a pair, and select **Run embeddings**. Models run one at a time and download any uncached checkpoints from Hugging Face. Allow about 6 GB for the model cache, plus space for the Python environment. Use `serve --cache-dir /path/to/cache` to choose a cache location, or `serve --ephemeral` to keep one model download at a time and release its storage between models. Ephemeral mode downloads the models again for later comparisons. [Local runner](http://127.0.0.1:8765)

Entered names go to the runner on this device. The runner processes names in memory and discards them after the comparison.

## Regenerate the example results

With the Python environment installed and Node.js on your path, run the benchmark from the project directory.

```sh
.venv/bin/python embeddings.py benchmark
```

The benchmark uses the page's normalization and pinned model revisions, then writes the completed results into `index.html`. It uses a temporary cache for one model at a time by default. Allow about 1.2 GB of temporary storage in addition to the Python environment. Add `--cache-dir /path/to/cache` to reuse a persistent cache, or `--output results.json` to write the results to a separate file.

On Linux, if disk space is tight and memory is available, use a temporary cache in shared memory.

```sh
TMPDIR=/dev/shm .venv/bin/python embeddings.py benchmark
TMPDIR=/dev/shm .venv/bin/python embeddings.py serve --ephemeral
```
