# TacticView

Pause any football match on your screen, draw around the part of the pitch you care about, and get a plain-language explanation of what's happening there tactically.

TacticView is a macOS menu bar app. It works over anything that shows video: YouTube in a browser, VLC, a downloaded match. Everything runs on your machine: player detection with YOLO, the geometry in Python, and the explanation from local models, a video model through [MLX](https://github.com/ml-explore/mlx) and an image model through [Ollama](https://ollama.com). Nothing is uploaded.

## How it works

1. Pause the video and press **⌥⇧T** (or click the menu bar icon → *Capture zone*).
2. The screen freezes under a dimmed overlay. **Drag a loop** around a zone: the back line, a half-space, the box. Hold **Shift** for a rectangle, or just **click** to use the whole frame.
3. A quick, rule-based reading appears straight away. The local model's fuller explanation replaces it a few seconds later.
4. **Hover** over any player for details: team, nearest opponent, whether a pass to them is on.

| Key / action | Does |
|---|---|
| Drag | Draw a freehand zone |
| Shift + drag | Rectangle zone |
| Click | Analyse the whole frame |
| Hover a player | Player details |
| Right-click a player | Switch team (A → B → other), when detection gets it wrong |
| **B**, then click | Mark where the ball is (if it wasn't found) |
| **N** | Draw a new zone on the same frame |
| **R** | Refresh the explanation |
| Type in the panel + Enter | Ask a specific question about the zone |
| **Esc** | Close the overlay |

## Live mode: explain how the moment built up

Turn on **Live mode** in the menu bar menu. While it's on, TacticView keeps the last ~12 seconds of the screen in memory (6 frames a second, compressed, never written to disk). When you pause and press ⌥⇧T, it takes the seconds before the pause and has a video model watch them:

1. **Trim the pause.** Frames recorded after you paused are all the same picture, so they're dropped.
2. **Find the last camera change.** Broadcasts cut to close-ups and dissolve into replays, and mixing camera angles confuses the model. Hard cuts always split the clip. Softer changes (a dissolve, or someone walking right past the camera) split it only if at least 2 seconds of footage would be left.
3. **Crop to your zone.** The last ~6 seconds are cropped to the zone you drew (plus a margin) and scaled up, so players are several times larger than in the full frame.
4. **Watch.** [Qwen2.5-VL 7B](https://huggingface.co/mlx-community/Qwen2.5-VL-7B-Instruct-4bit) (4-bit, MLX) takes the clip as real video input, along with what detection found on the paused frame, and explains how the moment developed.

The quick rule-based read still appears instantly. The video explanation (about 15–25 s on an M5) replaces it. If there's no recent footage, the clip is under a second, or the video model fails, TacticView falls back to reading the paused frame and says so in the confidence note.

The video model is good at the story (who attacked, a goal, a press, a turnover) and weaker on details. In testing it described a free kick as a move passed in from a teammate. Treat specifics as a lead to check, not a fact.

## What it looks at

Each capture goes through four stages (all in `tacticview/`):

| Stage | File | What happens |
|---|---|---|
| Detect | `vision.py` | YOLO11 finds people and the ball. People standing off the grass (crowd, bench) are dropped using a grass-colour mask of the pitch. |
| Teams | `vision.py` | Shirt colours (grass pixels removed) are clustered into two teams. Players whose shirt fits neither, usually referees and goalkeepers, are marked "other". |
| Facts | `scene.py` | Who has the ball, pressure on the carrier, open vs blocked passing lanes, numbers in your zone (overloads), and the widest gaps in the defending line. |
| Explain | `explain.py` | The frame, with your zone outlined and players labelled, plus a close-up of the zone and the facts as JSON, go to `qwen2.5vl:7b`. It returns a structured explanation: headline, what's happening, key points, what's next, and how confident it is. |
| Record (Live) | `recorder.py` | The rolling screen buffer, pause trimming and camera-change detection. |
| Watch (Live) | `video_explain.py` | Crops the clip to the zone, writes a temporary MP4 and runs Qwen2.5-VL on it through MLX. |

Distances are estimates. With no pitch calibration, the scale comes from how tall players look at each height on screen (about 1.8 m), with a correction for the camera looking down the pitch. They're good for "tight" vs "lots of space", not for exact measurements, and the app labels them "≈".

### Why not the existing tools?

Second Spectrum, SkillCorner and StatsBomb build tracking data from video and sell tactical analysis to clubs. Those are expensive, pro-facing tools built on full tracking data. TacticView works from a single paused frame of whatever you're watching, and explains it in plain language for a fan, an amateur coach or a writer.

## Setup

Requires macOS on Apple Silicon (it also runs on Intel, more slowly), Python 3.12 and Ollama.

```bash
# 1. Python environment
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Local models
ollama pull qwen2.5vl:7b     # image model for paused frames, ~6 GB
ollama pull qwen2.5:7b       # optional text-only fallback
.venv/bin/hf download mlx-community/Qwen2.5-VL-7B-Instruct-4bit   # video model for Live mode, ~5.5 GB

# 3. Run (YOLO weights, about 40 MB, download to models/ on first run)
.venv/bin/python -m tacticview
```

### macOS permissions

The first time, macOS asks for two permissions for the app you launch TacticView from (Terminal, iTerm or VS Code). Grant them under **System Settings → Privacy & Security**:

- **Screen Recording**, to capture the paused frame. Without it, captures show only your desktop wallpaper.
- **Accessibility** (and on some versions **Input Monitoring**), for the global ⌥⇧T hotkey. Without it, use the menu bar icon instead; the menu says when the hotkey isn't available.

Restart TacticView after granting them.

### Without a screen

Analyse a still image, or a moment in a video file, from the command line. It prints the facts and the explanation as JSON:

```bash
.venv/bin/python -m tacticview frame.jpg --zone 100,200,800,200,800,700,100,700 --save annotated.jpg
.venv/bin/python -m tacticview frame.jpg --no-llm          # facts only
.venv/bin/python -m tacticview match.mp4 --at 148.8 --seconds 6 --zone 200,150,854,150,854,480,200,480
```

With a video, `--at` is the moment to pause on; the video model watches the `--seconds` before it, cut at the last camera change, exactly as Live mode does.

The menu bar app can also open an image file (*Analyse an image file…*).

## Configuration

| Variable | Default | |
|---|---|---|
| `TACTICVIEW_VISION_MODEL` | `qwen2.5vl:7b` | Ollama model that sees the frame |
| `TACTICVIEW_TEXT_MODEL` | `qwen2.5:7b` | Fallback when the vision model isn't installed or fails |
| `TACTICVIEW_YOLO` | `yolo11m.pt` | Detector weights; `yolo11s.pt` is faster, `yolo11l.pt` finds smaller players |
| `TACTICVIEW_LLM_TIMEOUT` | `240` | Seconds to wait for the model |
| `TACTICVIEW_VIDEO_MODEL` | `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` | MLX video model for Live mode (a Hugging Face id or a local folder) |
| `TACTICVIEW_CLIP_SECONDS` | `6` | How much play before the pause the video model watches |
| `TACTICVIEW_LIVE_FPS` | `6` | Frames a second Live mode records |
| `TACTICVIEW_VIDEO_FPS` | `3` | Frames a second the video model samples from the clip |
| `TACTICVIEW_VIDEO_MAX_SIDE` | `672` | Pixel size of the longest side of the cropped clip |
| `OLLAMA_HOST` | `http://localhost:11434` | Where Ollama runs |

If Ollama isn't running, TacticView still works and gives the rule-based reading.

## Limitations

- **Without Live mode, one frame and no motion.** It can't see runs, speed or where the ball is going.
- **Live mode watches the screen.** While it's on, it grabs your screen 6 times a second (in memory only), which costs some CPU and battery. Turn it off when you're not watching football.
- **Only visible players count.** Broadcast cameras often show half the teams.
- **Wide shots have tiny players.** Detection misses some, and the ball is often too small to find. Press **B** to mark it.
- **Team colours can confuse it**: similar kits, shadows, a keeper in a colour close to the other team's. Right-click to fix.
- **A 7B model sometimes overstates or repeats itself.** The confidence note and the facts it got are shown so you can judge.

## Development

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m pyflakes tacticview tests
```

Ideas for next steps: player tracking across the Live clip so the video model gets hard facts about runs and passes (motion trails on the overlay, a timeline scrubber); pitch calibration (click four pitch markings) for real metre distances and a top-down board; a vision model fine-tuned on tactical descriptions.
