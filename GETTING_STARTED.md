# Getting started with LectureLens (no experience needed)

This walks you through running LectureLens on Windows from scratch and tells you what you
should see at each step. It takes about 10 minutes the first time, and about 10 seconds
after that.

## What LectureLens does

You give it a lecture video (for example a Zoom recording). It:

1. **Listens** to the audio and writes out every word with its timestamp.
2. **Makes it searchable**, so typing "what's on the exam" finds the right moment even if the professor used different words.
3. **Takes snapshots** of each slide.
4. **Flags exam hints**, like "make sure you know this, it will be on the midterm".

Click any search result, slide or alert and the video jumps straight to that moment.
Everything runs on your own computer. Nothing is uploaded anywhere.

---

## Step 1: Install two free tools (one time only)

LectureLens needs **uv** (it installs Python and everything else for you) and **FFmpeg**
(it reads video files).

1. Press the **Windows key**, type `PowerShell`, and press **Enter**. A window with a
   blue or black background opens. That's a terminal.
2. Copy this line, paste it in (right-click pastes), and press **Enter**:
   ```
   winget install --id astral-sh.uv -e
   ```
   **You should see** a progress bar and then `Successfully installed`.
   If it asks you to agree to terms, type `Y` and press Enter.
3. Do the same with this line:
   ```
   winget install --id Gyan.FFmpeg -e
   ```
   **You should see** `Successfully installed` again.
4. **Close the PowerShell window.** New tools only work in windows opened *after* they
   were installed.

> Already have both? Skip to step 2. If `winget` says "not recognized", install
> "App Installer" from the Microsoft Store, then try again.

## Step 2: Start the app

1. Open File Explorer and go to the project folder:
   `Documents\LectureLens`
2. **Double-click `start-lecturelens.cmd`.**
3. A black window opens. **You should see:**
   ```
    Starting LectureLens...
    The very first start installs everything and can take several minutes.
    Your browser will open at http://localhost:8501
   ```
   - **First time only:** it downloads Python and the libraries. This can take a few
     minutes on a slow connection, and it may look frozen. It isn't, so wait.
   - Then you'll see `starting UI on http://localhost:8501` and
     `You can now view your Streamlit app in your browser.`
4. Your web browser opens to **http://localhost:8501**. If it doesn't, open your browser
   and type that address yourself.

> ⚠️ **Keep the black window open** while you use the app. Closing it stops LectureLens.
> To quit, close that window.

## Step 3: Look around (the demo lecture)

**You should see** a page titled **LectureLens** with:

- A **sidebar on the left** with a "Lecture" dropdown (showing `demo_lecture.mp4 (1:17)`)
  and an **"➕ Add a recording"** section.
- A **video player** in the middle showing a blue slide that says "Dynamic Programming".
- Five **tabs** under the video: 🔍 Search · 📝 Transcript · 🖼️ Slides · 🚨 Exam alerts ·
  🗣️ Speakers.

> If the dropdown is empty, see "Add your own lecture" below to process a video first.

Try each tab:

| Tab | What to do | What you should see |
|---|---|---|
| 🔍 **Search** | Type `what will be on the exam` and press Enter | Results with a **▶ time** button, a score and a text snippet. The first search takes a few seconds. Click **▶ 0:00** or **▶ 0:45**: the video jumps there and starts playing. |
| 📝 **Transcript** | Scroll | Every sentence with its time and a colored speaker name. Click any ▶ time to jump. Use **Filter** to find a word. |
| 🖼️ **Slides** | Look | 3 slide pictures: "Dynamic Programming", "Memoization vs Tabulation", "Fibonacci and Knapsack". Click ▶ under one to jump to when it appeared. |
| 🚨 **Exam alerts** | Look | 2 alerts. One at **0:21** with red tags `make sure you know` and `on the exam`, and the sentence around it. |
| 🗣️ **Speakers** | Type `Professor` and click **Save names** | The name replaces `SPEAKER_00` everywhere. (The demo has two voices, but speaker separation is optional and off, so everything shows as one speaker.) |

## Step 4: Add your own lecture

1. Find your recording's file path: in File Explorer, **Shift + right-click** the video,
   choose **Copy as path**.
2. In the app sidebar, open **➕ Add a recording**, keep **Path on disk** selected, and
   paste the path into **Full path** (quotes are fine).
3. Leave the other settings as they are and click **Process**.
4. **You should see** a "Processing …" box with a live log:
   - `audio running` → `done`: the sound track is extracted (seconds).
   - `transcribing ━━━━━ 40%`: the slow part. On a 4 GB laptop, expect roughly
     **10–20 minutes per hour of lecture**.
   - `merge`, `chunk`, `index`, `slides`, `alerts`: these finish quickly.
5. When it says **Done**, your lecture is selected automatically and every tab works on it.

Processing the same file again is instant: each step remembers its results.

> **Very large files:** use "Path on disk", not "Upload". Uploads are held in memory, and a
> 1 GB video could run a 4 GB laptop out of RAM.

## If something goes wrong

| You see | Fix |
|---|---|
| `uv is not installed` or `FFmpeg is not installed` in the black window | Do step 1 again, close the window, then double-click the start file again. |
| Browser says "This site can't be reached" | The black window was closed or is still starting. Wait 30 seconds and refresh, or double-click the start file again. |
| Processing fails with `File not found` | The path is wrong. Use **Copy as path** again (step 4). |
| The video plays but doesn't jump | Click the ▶ button, not the transcript text. Some MKV/HEVC files can't play in browsers, but search and everything else still works. |
| Search results seem off for a noisy recording | Transcription errors carry over (e.g. "knapsack" heard as "NAFSAQ"). Try the `small.en` model in **Whisper model** (slower, more accurate) and tick **Re-run all stages**. |

## Where things are stored

- **Your processed lectures:** `C:\Users\<you>\LectureLensData` (set in the project's `.env` file).
- **Downloaded AI models:** `C:\Users\<you>\.cache` (about 210 MB in total).
- **The Python environment:** `C:\Users\<you>\.venvs\lecturelens`. It's kept out of OneDrive on purpose.

Deleting a lecture's folder in `LectureLensData` removes it from the app.
