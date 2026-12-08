# Taylor Swift Schwartz Values

Score song lyrics for the 19 refined Schwartz values with the ValuesML-trained Hierocles of Alexandria classifier. Each song is a document that can be scored by line, part, or whole song.

## Setup

Download and extract the repository using **Code → Download ZIP** on GitHub, or clone it with Git.

1. Open a terminal (PowerShell on Windows) and install `uv` using the command for your operating system. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

   **Windows (PowerShell)**

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   **macOS and Linux**

   ```sh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Close and reopen your terminal after installing `uv`.

2. Change to the repository folder and install the locked dependencies. Replace `path/to/repo` with the folder you extracted or cloned.

   ```sh
   cd "path/to/repo"
   uv sync --locked
   ```

   `uv` downloads Python 3.11 if needed and installs the dependencies from `uv.lock` in `.venv`. You can run the commands below without activating the environment.

## Run the sample

From the repository folder, run the following command to score the three synthetic songs in `lyrics/`.

```powershell
uv run main.py
```

The command automatically downloads the pinned Hierocles of Alexandria checkpoint from Hugging Face on the first run. Allow about 17 GB for the weights. Rerunning the command after an interruption fetches the missing files, and later runs can load the complete cache offline. [Model checkpoint](https://huggingface.co/SotirisLegkas/multi-head-xlm-xl-tokens-38/tree/0cabc94028e02563bfbc1d733ad22b16b1403afe)

The classifier uses CPU inference on machines without a supported CUDA GPU, including those with Intel Iris Xe only. CPU inference needs enough available memory to load the model and can be slow.

After the model loads, the progress bar shows the current song, completed segments across the corpus, elapsed time, and an estimated time remaining. Progress goes to stderr, leaving stdout available for the printed JSON.

## Add songs

Save UTF-8 `.txt` files directly in `lyrics/`, one song per file. Use a distinct filename for each song and keep the original lyric line breaks. The filename without `.txt` becomes the song ID. Mark the first song part with a standalone square-bracketed label such as `[Verse 1]`. Put the title, if present, above that label. Scoring starts with the lyrics after the first label and skips all standalone section labels. The script trims surrounding whitespace and keeps repeated lines and lyrics containing inline brackets.

To use a different input directory and output file, pass their paths when you run the script. `--cpu` forces CPU inference.

```powershell
uv run main.py --lyrics-dir lyrics --output results.jsonl --cpu
```

## Choose the segmentation

- `line` scores each nonblank lyric line separately. This is the default.
- `part` scores each lyric block separated by a blank line or a standalone bracketed heading.
- `song` submits the entire song as a single segment. The classifier caps input at 512 tokens, so long text can be truncated.

```powershell
uv run main.py --segment-on part --plot
```

## Read the results

Each line of `results.jsonl` is one JSON object with the song `id`, `language`, `segment_on`, `segments`, and `values`. The `values` list follows the same order as `segments`. Each entry contains an `attained` and a `constrained` score for each of the 19 refined values. The script also prints each song's JSON in a readable multi-line format.

Treat the scores as model predictions about the text. The classifier can use the two previous segments within a song as context. Record the corpus version, transcription choices, and segmentation rules when reporting results. [Classifier implementation](https://github.com/touche-webis-de/valueeval24-hierocles-of-alexandria/blob/9759b872a8ffc2eee3b3ecd0bacaeb465af74d00/src/valueeval24_hierocles_of_alexandria/value_classifier.py) · [GESIS Methods Hub tutorial](https://methodshub.gesis.org/library/tutorials/pyvalues-tutorial/2/) · [pyvalues documentation](https://valueeval.github.io/pyvalues/v0.11.1/)

## Plot values by segment

Use the existing scores to generate one interactive HTML heatmap per song in `values-by-segment/` without loading the model.

```powershell
uv run main.py --plot-only
```

Use `--plot` to save the heatmaps after classification. You can also specify an output directory.

```powershell
uv run main.py --plot figures
```

The script generates a separate heatmap for every song record in the results file. Figure filenames use the song IDs, with a suffix when needed to keep names unique. Rows are Schwartz values, and columns are numbered in the order they were scored. The x-axis uses the saved segmentation mode. For older results, multiline text is treated as `part` and single-line text as `line`. Use `--plot-only --segment-on MODE` to label older results explicitly. Use `--output` with `--plot-only` to read a different results file.

The top-left triangle shows attainment from white at 0 to deep blue at 1. The bottom-right triangle shows constraint from white at 0 to dark yellow at 1. Each triangle shows its score rounded to one decimal place.

### Explore and export interactive heatmaps

Open a song's `.html` file in `values-by-segment/` in your browser. Each file embeds the lyric text and works offline. Hover over any part of a column, or focus it with Tab, to preview its lyric text. If a column was scored as a multi-line segment, the preview shows the full segment.

Choose **Both**, **Attained only**, or **Constrained only** under **Show scores**. Single-score views fill each cell with the selected score. Use **Download PNG** or **Download SVG** to save the selected heatmap as a static image. The lyric overlay is available in the HTML file.

Use `--plot-metric attained` or `--plot-metric constrained` to set the opening view.

```powershell
uv run main.py --plot-only --plot-metric attained
```

## AI use

The project's development disclosure and intended use under the EU AI Act are recorded in [aidecl.yaml](aidecl.yaml). [AI Declaration Format](https://aidecl.org/)

## Licensing

The software and its documentation are available under the [MIT License](LICENSE).

All files in `lyrics/` are covered by the [CC0 1.0 Universal public domain dedication](lyrics/LICENSE).
