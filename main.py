from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from tqdm import tqdm

from song_results import ScoredSong, SegmentMode

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    import pyvalues
    from valueeval24_hierocles_of_alexandria import ValueEval24Classifier


MODEL_REPOSITORY = "SotirisLegkas/multi-head-xlm-xl-tokens-38"
MODEL_REVISION = "0cabc94028e02563bfbc1d733ad22b16b1403afe"
MODEL_FILES = (
    "added_tokens.json",
    "config.json",
    "model-00001-of-00004.safetensors",
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
    "model-00004-of-00004.safetensors",
    "model.safetensors.index.json",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
DEFAULT_PLOT_DIR = Path("values-by-segment")
PART_LABEL = re.compile(r"\[[^\[\]]*\]")


def ensure_model() -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        cached_path = Path(snapshot_download(
            MODEL_REPOSITORY, revision=MODEL_REVISION, local_files_only=True
        ))
    except LocalEntryNotFoundError:
        missing = list(MODEL_FILES)
    else:
        missing = [name for name in MODEL_FILES if not (cached_path / name).is_file()]
        if not missing:
            return cached_path

    print(
        f"Downloading model files from Hugging Face ({len(missing)} needed). "
        "The full checkpoint is about 17 GB.",
        file=sys.stderr,
        flush=True,
    )
    model_path = Path(snapshot_download(
        MODEL_REPOSITORY, revision=MODEL_REVISION, allow_patterns=missing, token=False
    ))
    if any(not (model_path / name).is_file() for name in missing):
        raise RuntimeError("The cached model is incomplete.")
    return model_path


def segment_lyrics(text: str, segment_on: SegmentMode = "line") -> list[str]:
    parts = []
    current_part = []
    found_part_label = False
    for raw_line in text.removeprefix("\ufeff").splitlines():
        line = raw_line.strip()
        if PART_LABEL.fullmatch(line):
            found_part_label = True
        elif line and found_part_label:
            current_part.append(line)
            continue
        if current_part:
            parts.append(current_part)
            current_part = []
    if current_part:
        parts.append(current_part)

    if segment_on == "line":
        return [line for part in parts for line in part]
    segments = ["\n".join(part) for part in parts]
    if segment_on == "song" and segments:
        return ["\n\n".join(segments)]
    return segments


def load_documents(paths: list[Path], segment_on: SegmentMode = "line") -> list[pyvalues.Document]:
    from pyvalues import Document

    documents = []
    for path in paths:
        try:
            segments = segment_lyrics(path.read_text(encoding="utf-8"), segment_on)
        except UnicodeDecodeError as error:
            raise ValueError(f"Save {path} as a UTF-8 text file.") from error
        if not segments:
            raise ValueError(f"{path} needs a standalone section label like [Verse 1] followed by lyrics.")
        documents.append(Document(id=path.stem, language="en", segments=segments))
    return documents


def classify_lyrics(
    classifier: ValueEval24Classifier, documents: list[pyvalues.Document],
    segment_on: SegmentMode = "line",
) -> Iterator[ScoredSong]:
    total_segments = sum(len(document.segments or []) for document in documents)
    with tqdm(
        total=total_segments, desc="Classifying lyrics", unit=segment_on, dynamic_ncols=True
    ) as progress:
        for index, document in enumerate(documents, start=1):
            progress.set_postfix_str(f"song {index}/{len(documents)} {document.id}")
            values = []
            for value in classifier.classify_segments_for_refined_values_with_attainment(
                document.segments or [], language=document.language
            ):
                values.append(value)
                progress.update()
            yield ScoredSong(
                id=document.id,
                language=document.language,
                segments=document.segments,
                values=values,
                segment_on=segment_on,
            )


def write_results(results: Iterable[ScoredSong], output: Path) -> None:
    # Keep any previous results until the entire classification succeeds.
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            for result in results:
                temporary.write(result.model_dump_json() + "\n")
                tqdm.write(result.model_dump_json(indent=2, ensure_ascii=True), file=sys.stdout)
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)


def run_classification(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    paths = sorted(path for path in args.lyrics_dir.glob("*.txt") if path.is_file())
    if not paths:
        parser.error(f"No .txt files found in {args.lyrics_dir}.")
    if args.output.resolve() in {path.resolve() for path in paths}:
        parser.error("The output file must be different from the lyric files.")

    try:
        segment_on = args.segment_on or "line"
        documents = load_documents(paths, segment_on)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    try:
        model_path = ensure_model()
    except (OSError, RuntimeError):
        parser.exit(
            1,
            "Could not prepare the Hierocles of Alexandria model. "
            "Check your connection to Hugging Face and free disk space, then rerun.\n",
        )

    print(
        f"Loading Hierocles of Alexandria to classify {len(documents)} song(s).",
        file=sys.stderr,
        flush=True,
    )
    import torch
    from valueeval24_hierocles_of_alexandria import ValueEval24Classifier

    classifier = ValueEval24Classifier(use_cpu=args.cpu, model_name_or_path=str(model_path))
    with torch.inference_mode():
        write_results(classify_lyrics(classifier, documents, segment_on), args.output)
    print(f"Saved {len(documents)} song(s) to {args.output}.", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score and plot Schwartz values in English song lyrics."
    )
    parser.add_argument(
        "--lyrics-dir",
        type=Path,
        default=Path("lyrics"),
        help="input directory (default: lyrics)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results.jsonl"),
        help="JSON Lines file to write or plot (default: results.jsonl)",
    )
    parser.add_argument("--cpu", action="store_true", help="force CPU inference")
    parser.add_argument(
        "--segment-on", "--segment_on", choices=("line", "part", "song"),
        help="unit to classify (default: line); optionally label older results when plotting only",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        nargs="?",
        const=DEFAULT_PLOT_DIR,
        metavar="DIR",
        help="save one interactive HTML heatmap per song (default directory: values-by-segment)",
    )
    parser.add_argument(
        "--plot-only", action="store_true", help="save HTML heatmaps from the existing JSON Lines file"
    )
    parser.add_argument(
        "--plot-metric", choices=("both", "attained", "constrained"), default="both",
        help="scores to show when the heatmap opens (default: both)",
    )
    args = parser.parse_args()

    plot_dir = args.plot
    if args.plot_only and plot_dir is None:
        plot_dir = DEFAULT_PLOT_DIR
    if plot_dir is not None:
        if plot_dir.resolve() == args.output.resolve():
            parser.error("The plot directory must be different from the JSON Lines file.")
        if plot_dir.exists() and not plot_dir.is_dir():
            parser.error(f"The plot destination must be a directory. Found a file at {plot_dir}.")

    if not args.plot_only:
        run_classification(parser, args)
    if plot_dir is not None:
        from plot_values import save_plots

        try:
            count = save_plots(args.output, plot_dir, args.plot_metric, segment_on=args.segment_on)
        except (OSError, ValueError) as error:
            parser.exit(1, f"Could not save the song figures. {error}\n")
        unit = "figure" if count == 1 else "figures"
        print(f"Saved {count} {unit} to {plot_dir}.", file=sys.stderr)


if __name__ == "__main__":
    main()
