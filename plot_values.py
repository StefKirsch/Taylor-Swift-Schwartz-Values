from __future__ import annotations

import re
from base64 import b64encode
from html import escape
from io import BytesIO
from json import dumps
from pathlib import Path, PureWindowsPath
from string import Template
from tempfile import NamedTemporaryFile
from textwrap import fill
from unicodedata import normalize

from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from pyvalues import RefinedValuesWithAttainment, ValuesAnnotatedDocument


ScoredSong = ValuesAnnotatedDocument[RefinedValuesWithAttainment]
ATTAINED_COLORS = LinearSegmentedColormap.from_list(
    "attained", ["#ffffff", "#7798d2", "#0b226b"], N=2048,
)
CONSTRAINED_COLORS = LinearSegmentedColormap.from_list(
    "constrained", ["#ffffff", "#edcf55", "#785a00"], N=2048,
)
SCORE_COLORS = {"attained": ATTAINED_COLORS, "constrained": CONSTRAINED_COLORS}
SCORE_VIEWS = {
    "both": ("attained", "constrained"),
    "attained": ("attained",),
    "constrained": ("constrained",),
}
SCORE_VIEW_LABELS = {"both": "Both", "attained": "Attained only", "constrained": "Constrained only"}
CELL_CORNERS = ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
SPLIT_CELLS = {
    "attained": (CELL_CORNERS[:2] + CELL_CORNERS[3:], (-0.145, -0.27)),
    "constrained": (CELL_CORNERS[1:], (0.145, 0.27)),
}
SPLIT_LABELS = {"attained": "Attained · top left", "constrained": "Constrained · bottom right"}
SCORE_RANGE = Normalize(0, 1)
TEXT_COLOR = "#263342"
EXPORT_DPI = 165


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
    axis: Axes, lines: list[dict[str, dict[str, float]]], plot_metric: str = "both"
) -> tuple[PolyCollection, ...]:
    value_names = list(lines[0])
    layers = []
    for metric in SCORE_VIEWS[plot_metric]:
        cmap = SCORE_COLORS[metric]
        corners, (offset_x, offset_y) = (
            SPLIT_CELLS[metric] if plot_metric == "both" else (CELL_CORNERS, (0, 0))
        )
        cells = []
        cell_scores = []
        for column, scores in enumerate(lines, start=1):
            for row, name in enumerate(value_names, start=1):
                score = scores[name][metric]
                cell_scores.append(score)
                cells.append([(column + x, row + y) for x, y in corners])
                red, green, blue, _ = cmap(score)
                brightness = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                axis.text(
                    column + offset_x, row + offset_y, f"{score:.1f}",
                    ha="center", va="center", fontsize=6.7,
                    color="white" if brightness < 0.46 else TEXT_COLOR,
                )
        layer = PolyCollection(
            cells, array=cell_scores, cmap=cmap, norm=SCORE_RANGE,
            edgecolors="#d7dee8", linewidths=0.4,
        )
        axis.add_collection(layer, autolim=False)
        layers.append(layer)

    axis.set_xticks(range(1, len(lines) + 1))
    axis.set_yticks(range(1, len(value_names) + 1), value_names)
    axis.set_xlim(0.5, len(lines) + 0.5)
    axis.set_ylim(len(value_names) + 0.5, 0.5)
    axis.set_aspect("equal")
    axis.tick_params(axis="both", length=0, labelsize=8.5, pad=5, colors=TEXT_COLOR)
    axis.set_xlabel("Lyric line number", fontsize=10, color=TEXT_COLOR, labelpad=8)
    axis.spines[:].set_visible(False)
    return tuple(layers)


def build_song_figure(
    lines: list[dict[str, dict[str, float]]], title: str, plot_metric: str
) -> tuple[Figure, Axes]:
    wrapped_title = fill(title, width=72)
    cell_size = max(0.47, 0.08 * len(str(len(lines))))
    grid_width, grid_height = cell_size * len(lines), cell_size * len(lines[0])
    bottom = 1.4
    width = max(7.5, 2.45 + grid_width + 0.32)
    height = bottom + grid_height + 1.08 + 0.2 * wrapped_title.count("\n")
    left = (width - grid_width + 2.45 - 0.32) / 2
    figure = Figure(figsize=(width, height), facecolor="#f7f9fb")
    axis = figure.add_axes((left / width, bottom / height, grid_width / width, grid_height / height))
    layers = plot_song(axis, lines, plot_metric)

    figure.text(
        0.32 / width, 1 - 0.22 / height, "Schwartz values by lyric line",
        fontsize=22, weight="bold", color=TEXT_COLOR, va="top",
    )
    figure.text(
        0.32 / width, 1 - 0.68 / height, wrapped_title,
        fontsize=11, weight="bold", color=TEXT_COLOR, va="top", parse_math=False,
    )
    key_width = 3.2
    key_gap = 0.42
    key_left = (width - len(layers) * key_width - (len(layers) - 1) * key_gap) / 2
    for index, (layer, metric) in enumerate(zip(layers, SCORE_VIEWS[plot_metric])):
        label = SPLIT_LABELS[metric] if plot_metric == "both" else metric.capitalize()
        x = key_left + index * (key_width + key_gap)
        key_axis = figure.add_axes((x / width, 0.52 / height, key_width / width, 0.14 / height))
        colorbar = figure.colorbar(layer, cax=key_axis, orientation="horizontal", ticks=[0, 0.5, 1])
        colorbar.outline.set_edgecolor("#cbd4df")
        key_axis.set_title(label, fontsize=9, loc="left", color=TEXT_COLOR, pad=5)
        key_axis.tick_params(labelsize=8, length=3, colors=TEXT_COLOR)
    return figure, axis


def interactive_song_html(
    lines: list[dict[str, dict[str, float]]], segments: list[str] | None,
    title: str, filename: str, plot_metric: str,
) -> str:
    figure, axis = build_song_figure(lines, title, plot_metric)
    width, height = figure.get_size_inches()
    grid = axis.get_position()
    # Embed the SVGs for offline viewing and browser downloads.
    images = {}
    for view in SCORE_VIEWS:
        view_figure = figure if view == plot_metric else build_song_figure(lines, title, view)[0]
        with BytesIO() as image:
            view_figure.savefig(image, format="svg", dpi=EXPORT_DPI)
            images[view] = b64encode(image.getvalue()).decode("ascii")
        view_figure.clear()

    options = []
    for view, label in SCORE_VIEW_LABELS.items():
        selected = " selected" if view == plot_metric else ""
        options.append(f'<option value="{view}"{selected}>{label}</option>')

    columns = []
    for number, line in enumerate(segments or ["Lyric text unavailable."] * len(lines), start=1):
        label = f"Line {number}"
        lyric = escape(line)
        columns.append(
            f'<button type="button" data-label="{label}" data-line="{lyric}" '
            f'aria-label="{label}: {lyric}"></button>'
        )

    template = Path(__file__).with_name("interactive_plot.html").read_text(encoding="utf-8")
    return Template(template).substitute(
        title=escape(title), filename=escape(filename), options="\n".join(options),
        columns="\n".join(columns), images=dumps(images),
        grid_left=f"{grid.x0:.8%}", grid_top=f"{1 - grid.y1:.8%}",
        grid_width=f"{grid.width:.8%}", grid_height=f"{grid.height:.8%}",
        display_width=round(width * 96), display_height=round(height * 96),
        export_width=int(width * EXPORT_DPI), export_height=int(height * EXPORT_DPI),
    )


def save_song_figure(
    song: ScoredSong, title: str, plot_path: Path, plot_metric: str = "both",
) -> None:
    lines = [score.model_dump(by_alias=True) for score in song.values]
    html = interactive_song_html(lines, song.segments, title, plot_path.stem, plot_metric)

    with NamedTemporaryFile(dir=plot_path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        temporary_path.write_text(html, encoding="utf-8")
        temporary_path.replace(plot_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def figure_filenames(titles: list[str]) -> list[str]:
    filenames = []
    used_names = set()
    for title in titles:
        stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", normalize("NFC", title)).strip(" .")
        # Leave room for the extension and any disambiguating suffix.
        stem = stem.encode("utf-8")[:220].decode("utf-8", errors="ignore").rstrip(" .") or "song"
        if PureWindowsPath(stem + ".html").is_reserved():
            stem = "song-" + stem
        name = f"{stem}.html"
        suffix = 2
        while name.casefold() in used_names:
            name = f"{stem}-{suffix}.html"
            suffix += 1
        used_names.add(name.casefold())
        filenames.append(name)
    return filenames


def save_plots(results_path: Path, plot_dir: Path, plot_metric: str = "both") -> int:
    songs = read_songs(results_path)
    titles = [song.id or f"Song {index}" for index, song in enumerate(songs, start=1)]
    paths = [plot_dir / name for name in figure_filenames(titles)]
    results_file = results_path.resolve()
    if any(path.resolve() == results_file for path in paths):
        raise ValueError("A song figure would overwrite the JSON Lines file. Choose a different plot directory.")

    plot_dir.mkdir(parents=True, exist_ok=True)
    for song, title, path in zip(songs, titles, paths):
        save_song_figure(song, title, path, plot_metric)
    return len(songs)
