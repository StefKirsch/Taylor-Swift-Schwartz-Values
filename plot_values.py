from __future__ import annotations

import re
from math import ceil
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from textwrap import fill
from unicodedata import normalize

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from pyvalues import RefinedValuesWithAttainment, ValuesAnnotatedDocument


ScoredSong = ValuesAnnotatedDocument[RefinedValuesWithAttainment]
ATTAINED_COLOR = "#17658a"
CONSTRAINED_COLOR = "#b65b24"
TEXT_COLOR = "#263342"
BAR_HEIGHT = 0.44


def read_songs(results_path: Path) -> list[ScoredSong]:
    songs = []
    with results_path.open(encoding="utf-8-sig") as results:
        for line_number, line in enumerate(results, start=1):
            if not line.strip():
                continue
            try:
                song = ScoredSong.model_validate_json(line)
            except ValueError as error:
                raise ValueError(f"Invalid song record on line {line_number} of {results_path}.") from error
            songs.append(song)
    if not songs:
        raise ValueError(f"No song records found in {results_path}.")
    return songs


def plot_song(
    axis: Axes,
    title: str,
    segments: list[dict[str, dict[str, float]]],
    score_scale: float,
) -> None:
    value_names = list(segments[0])
    row_positions = list(reversed(range(len(value_names))))
    segment_count = len(segments)
    segment_positions = range(1, segment_count + 1)
    height_per_score = BAR_HEIGHT / score_scale
    for row, name in zip(row_positions, value_names):
        if row % 2 == 0:
            axis.axhspan(row - 0.5, row + 0.5, color="#f0f4f7", linewidth=0)
        axis.axhline(row, color="#c6d0d9", linewidth=0.55)
        axis.bar(
            segment_positions,
            [segment[name]["attained"] * height_per_score for segment in segments],
            bottom=row, width=0.72, color=ATTAINED_COLOR, linewidth=0,
        )
        axis.bar(
            segment_positions,
            [-segment[name]["constrained"] * height_per_score for segment in segments],
            bottom=row, width=0.72, color=CONSTRAINED_COLOR, linewidth=0,
        )

    axis.set_title(
        title, loc="left",
        fontsize=12, fontweight="bold", color=TEXT_COLOR, pad=9, parse_math=False,
    )
    axis.set_yticks(row_positions, value_names)
    axis.set_ylim(-0.5, len(value_names) - 0.5)
    axis.set_xlim(0, segment_count + (1 if segment_count == 1 else 0.55))
    axis.set_xticks(segment_positions[::ceil(segment_count / 7)])
    axis.tick_params(axis="y", labelsize=7.6, length=0, pad=6, colors=TEXT_COLOR)
    axis.tick_params(axis="x", labelsize=8, length=3, colors=TEXT_COLOR)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#9daebd")


def save_song_figure(song: ScoredSong, title: str, score_scale: float, plot_path: Path) -> None:
    segments = [score.model_dump(by_alias=True) for score in song.values]
    wrapped_title = fill(title, width=72)
    heading_height = 1.65 + 0.2 * wrapped_title.count("\n")
    height = 4.65 + heading_height
    figure = Figure(figsize=(9.6, height), facecolor="#f7f9fb")
    axis = figure.subplots()
    figure.subplots_adjust(
        left=0.255, right=0.975, bottom=0.63 / height, top=1 - heading_height / height,
    )
    plot_song(axis, wrapped_title, segments, score_scale)

    figure.text(
        0.05, 1 - 0.28 / height, "Schwartz values by lyric segment",
        fontsize=22, weight="bold", color=TEXT_COLOR, va="top",
    )
    figure.text(
        0.05, 1 - 0.72 / height, f"Shared scale · A full-height bar represents a score of {score_scale:g}",
        fontsize=10, color=TEXT_COLOR, va="top",
    )
    figure.legend(
        handles=[
            Patch(facecolor=ATTAINED_COLOR, label="Attained (up)"),
            Patch(facecolor=CONSTRAINED_COLOR, label="Constrained (down)"),
        ],
        loc="upper left", bbox_to_anchor=(0.05, 1 - 0.96 / height),
        ncols=2, frameon=False, borderaxespad=0, fontsize=9, labelcolor=TEXT_COLOR,
    )
    figure.text(
        0.55, 0.23 / height, "Lyric segment (in song order)",
        ha="center", fontsize=10, color=TEXT_COLOR,
    )

    with NamedTemporaryFile(dir=plot_path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        figure.savefig(temporary_path, format=plot_path.suffix[1:].lower(), dpi=165)
        temporary_path.replace(plot_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def figure_filenames(titles: list[str], plot_format: str) -> list[str]:
    filenames = []
    used_names = set()
    for title in titles:
        stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", normalize("NFC", title)).strip(" .")
        # Leave room for the format and any disambiguating suffix.
        stem = stem.encode("utf-8")[:220].decode("utf-8", errors="ignore").rstrip(" .") or "song"
        if PureWindowsPath(stem + ".png").is_reserved():
            stem = "song-" + stem
        name = f"{stem}.{plot_format}"
        suffix = 2
        while name.casefold() in used_names:
            name = f"{stem}-{suffix}.{plot_format}"
            suffix += 1
        used_names.add(name.casefold())
        filenames.append(name)
    return filenames


def save_plots(results_path: Path, plot_dir: Path, plot_format: str) -> int:
    songs = read_songs(results_path)
    titles = [song.id or f"Song {index}" for index, song in enumerate(songs, start=1)]
    paths = [plot_dir / name for name in figure_filenames(titles, plot_format)]
    results_file = results_path.resolve()
    if any(path.resolve() == results_file for path in paths):
        raise ValueError("A song figure would overwrite the JSON Lines file. Choose a different plot directory.")

    largest_score = max(
        score for song in songs for segment in song.values for score in segment.to_list()
    )
    score_scale = max(0.1, ceil(largest_score * 10) / 10)
    plot_dir.mkdir(parents=True, exist_ok=True)
    for song, title, path in zip(songs, titles, paths):
        save_song_figure(song, title, score_scale, path)
    return len(songs)
