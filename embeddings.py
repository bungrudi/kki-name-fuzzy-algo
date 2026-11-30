"""Generate the embedding benchmark and serve private, on-device comparisons."""

import argparse
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from textwrap import indent
from threading import Lock


PAGE = Path(__file__).resolve().with_name("index.html")
HOST = "127.0.0.1"
PORT = 8765
ORIGIN = f"http://{HOST}:{PORT}"
DISTANCE_ENDPOINT = "/api/embedding-distance"
MAX_PAYLOAD_BYTES = 16 * 1024
MASK_CHARACTERS = frozenset("*•●■█")
BENCHMARK_INPUTS = ("name-match-core", "benchmark-pairs", "embedding-models")


def script_contents(html, element_id):
    pattern = rf'<script\b[^>]*\sid="{re.escape(element_id)}"[^>]*>(.*?)</script>'
    match = re.search(pattern, html, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"Missing script element {element_id!r} in {PAGE.name}")
    return match


def read_models(html):
    models = json.loads(script_contents(html, "embedding-models")[1])
    by_id = {model["id"]: model for model in models}
    if len(by_id) != len(models):
        raise ValueError("Duplicate embedding model ID")
    return by_id


def benchmark_pairs(html):
    """Use the existing JavaScript normalization and input validation."""
    node_script = """
        const fs = require('node:fs');
        const vm = require('node:vm');
        const {core, benchmark} = JSON.parse(fs.readFileSync(0, 'utf8'));
        const script = core + `\nJSON.stringify([
          ...fixtures.map((fixture, index) => ({...fixture, id: 'legacy-' + (index + 1)})),
          ...benchmark,
        ].map(({id, type = 'PERSON', v, b}) => {
          const rule = matchNames({verifiedName: v, bankName: b, holderType: type});
          return rule.score === null ? null : [id, rule.details.verified, rule.details.bank];
        }).filter(Boolean));`;
        process.stdout.write(vm.runInNewContext(script, {benchmark}, {timeout: 10000}));
    """
    source = {
        "core": script_contents(html, "name-match-core")[1],
        "benchmark": json.loads(script_contents(html, "benchmark-pairs")[1]),
    }
    try:
        result = subprocess.run(
            ["node", "-e", node_script],
            input=json.dumps(source),
            capture_output=True,
            check=True,
            text=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError("Node.js is required to generate the benchmark") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(error.stderr.strip()) from error
    pairs = json.loads(result.stdout)
    if len({pair[0] for pair in pairs}) != len(pairs):
        raise ValueError("Duplicate benchmark pair ID")
    return pairs


def configure_inference(threads):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch

    torch.set_num_threads(threads)


def encode_names(model, names, cache_dir):
    """Use the checkpoint's pooling and projection, then normalize to unit length."""
    import numpy as np
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(
        model["repo"],
        revision=model["revision"],
        device="cpu",
        cache_folder=cache_dir,
        trust_remote_code=False,
        token=False,
        model_kwargs={"use_safetensors": True},
    )
    embeddings = encoder.encode(
        names, prompt=model["prefix"], batch_size=32, show_progress_bar=False
    ).astype(np.float64)
    if embeddings.shape != (len(names), model["dimensions"]):
        raise ValueError(f"Unexpected embedding dimensions for {model['repo']}")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError(f"Invalid embedding norm for {model['repo']}")
    return dict(zip(names, embeddings / norms[:, None], strict=True))


def distance_between(verified_vector, bank_vector):
    return min(2.0, math.dist(verified_vector, bank_vector))


def model_cache(cache_dir, ephemeral):
    if ephemeral:
        return tempfile.TemporaryDirectory(prefix="name-match-model-")
    return nullcontext(cache_dir)


def atomic_write(path, contents):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            temporary.write(contents)
            temporary.close()
            if path.exists():
                temporary_path.chmod(path.stat().st_mode & 0o777)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def serialize_results(results):
    def mapping_lines(mapping):
        return ",\n".join(
            f"    {json.dumps(key)}: {json.dumps(value, ensure_ascii=False, allow_nan=False)}"
            for key, value in mapping.items()
        )

    return (
        "{\n"
        f'  "distances": {{\n{mapping_lines(results["distances"])}\n  }},\n'
        f'  "models": {{\n{mapping_lines(results["models"])}\n  }},\n'
        f'  "pairCount": {results["pairCount"]}\n'
        "}\n"
    )


def embed_results(html, results):
    data = script_contents(html, "embedding-results")
    safe = serialize_results(results).replace("<", "\\u003c")
    return html[:data.start(1)] + "\n" + indent(safe, "    ") + "    " + html[data.end(1):]


def run_benchmark(args):
    html = PAGE.read_text(encoding="utf-8")
    models = read_models(html)
    pairs = benchmark_pairs(html)
    names = list(dict.fromkeys(name for _, verified, bank in pairs for name in (verified, bank)))
    distances = {pair_id: {} for pair_id, _, _ in pairs}

    for index, (model_id, model) in enumerate(models.items(), start=1):
        print(f"[{index}/{len(models)}] {model['repo']}", flush=True)
        with model_cache(args.cache_dir, ephemeral=args.cache_dir is None) as cache_dir:
            vectors = encode_names(model, names, cache_dir)
        for pair_id, verified, bank in pairs:
            distances[pair_id][model_id] = distance_between(vectors[verified], vectors[bank])

    results = {
        "distances": distances,
        "models": {model_id: model["revision"] for model_id, model in models.items()},
        "pairCount": len(pairs),
    }
    output_path = args.output or PAGE
    if args.output:
        if args.output.resolve() == PAGE:
            raise ValueError("Omit --output to update the embedded data in index.html")
        updated = serialize_results(results)
    else:
        current = PAGE.read_text(encoding="utf-8")
        if any(script_contents(current, key)[1] != script_contents(html, key)[1]
               for key in BENCHMARK_INPUTS):
            raise RuntimeError("Benchmark inputs changed during inference. Run the benchmark again.")
        updated = embed_results(current, results)
    atomic_write(output_path, updated)
    print(f"Wrote {len(pairs)} scorable pairs × {len(models)} models to {output_path}")


def serve(args):
    models = read_models(PAGE.read_text(encoding="utf-8"))
    inference_lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def respond(self, status, content_type, body):
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def json_response(self, status, data):
            self.respond(status, "application/json", json.dumps(data).encode())

        def do_GET(self):
            if self.headers.get("Host") != f"{HOST}:{PORT}":
                self.json_response(403, {"error": "Open the local Name Match Lab URL."})
            elif self.path in ("/", "/index.html"):
                self.respond(200, "text/html; charset=utf-8", PAGE.read_bytes())
            else:
                self.json_response(404, {"error": "Page not found."})

        def do_POST(self):
            if self.headers.get("Host") != f"{HOST}:{PORT}" or self.headers.get("Origin") != ORIGIN:
                self.json_response(403, {"error": "Use the local Name Match Lab page."})
                return
            if self.path != DISTANCE_ENDPOINT:
                self.json_response(404, {"error": "Endpoint not found."})
                return
            if self.headers.get_content_type() != "application/json":
                self.json_response(415, {"error": "Expected an application/json request."})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_PAYLOAD_BYTES:
                    raise ValueError("Invalid request length")
                payload = json.loads(self.rfile.read(length))
                model = models[payload["model"]]
                verified, bank = payload["verifiedName"], payload["bankName"]
                if not all(usable_name(name) for name in (verified, bank)):
                    raise ValueError("Invalid names")
            except (KeyError, TypeError, ValueError):
                self.json_response(400, {"error": "Choose a listed model and enter two usable names."})
                return

            try:
                names = list(dict.fromkeys((verified, bank)))
                with inference_lock, model_cache(args.cache_dir, args.ephemeral) as cache_dir:
                    vectors = encode_names(model, names, cache_dir)
                distance = distance_between(vectors[verified], vectors[bank])
            except Exception as error:
                print(f"{model['repo']}: {type(error).__name__}", file=sys.stderr, flush=True)
                self.json_response(503, {"error": "Model unavailable. Check the runner and retry."})
                return
            self.json_response(200, {"distance": distance})

    with ThreadingHTTPServer((HOST, PORT), Handler) as server:
        print(f"Name Match Lab is available at {ORIGIN}", flush=True)
        server.serve_forever()


def usable_name(name):
    return (
        isinstance(name, str)
        and not MASK_CHARACTERS.intersection(name)
        and any(character.isalnum() for character in name)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("serve", help="Run Name Match Lab on the loopback interface")
    storage = live.add_mutually_exclusive_group()
    storage.add_argument("--cache-dir", help="Place reusable model weights in this directory")
    storage.add_argument("--ephemeral", action="store_true", help="Remove weights after each model")
    benchmark = commands.add_parser("benchmark", help="Regenerate the bundled synthetic distances")
    benchmark.add_argument("--cache-dir", help="Reuse weights in this directory across runs")
    benchmark.add_argument("--output", type=Path, help="Write a JSON file instead of embedding it")
    for command in (live, benchmark):
        command.add_argument("--threads", default=4, type=int, help="CPU threads to use (default: 4)")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    try:
        configure_inference(args.threads)
        if args.command == "serve":
            serve(args)
        else:
            run_benchmark(args)
    except KeyboardInterrupt:
        return
    except ModuleNotFoundError as error:
        parser.exit(1, f"Missing dependency {error.name}. See the README for setup.\n")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
