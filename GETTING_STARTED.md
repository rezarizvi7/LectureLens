# Getting started with LectureLens (no experience needed)

This walks you through running LectureLens on Windows from scratch and tells you what you
should see at each step. It takes about 10 minutes the first time, and about 10 seconds
after that.

## What LectureLens does

You give it a lecture video (for example a Zoom recording). It:

1. **Listens** to the audio and writes out every word with its timestamp.
2. **Works out who is speaking**, so a student's question isn't labeled as the lecturer.
3. **Makes it searchable**, so typing "what's on the exam" finds the right moment even if the professor used different words.
4. **Takes snapshots** of each slide.
5. **Flags exam moments**, like "make sure you know this, it will be on the midterm".

Click any search result, slide or flag and the video jumps straight to that moment.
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
    Your browser opens by itself when it's ready: http://127.0.0.1:8501
   ```
   - **First time only:** it downloads Python and the libraries. This can take a few
     minutes on a slow connection, and it may look frozen. It isn't, so wait.
   - Then you'll see `LectureLens is running at http://127.0.0.1:8501`.
4. Your web browser opens the app. If it doesn't, open your browser and go to
   **http://127.0.0.1:8501** yourself.

> ⚠️ **Keep the black window open** while you use the app. Closing it stops LectureLens.
> To quit, close that window.

## Step 3: Look around (the demo lecture)

### The Library

**You should see:**

- At the top, a **header**: the LectureLens lens logo on the left, a **search bar** in the
  middle, and on the right a **sun/moon button** (switches light and dark) and an amber
  **Add lecture** button.
- A **drop zone** with a dashed border that says "Drop a lecture video or audio file".
- **Lecture cards**: one for `demo_lecture` showing the blue "Dynamic Programming" slide,
  its length (`1:17`), the date, and **"2 exam moments · 2 speakers"**.

> If you see a big "Bring every lecture into focus." heading and no cards, you haven't
> added a lecture yet. Skip to step 4.

### A lecture

Click the **demo_lecture** card. **You should see two panels:**

| Left side | Right side |
|---|---|
| The **video player**, then a row of **3 slide pictures** ("Dynamic Programming", "Memoization vs Tabulation", "Fibonacci and Knapsack"), then **Speakers** and **Exam moments** boxes. | The **transcript**: each line has a colored **speaker pill** (e.g. "Lecturer" in blue, "Speaker 2" in green), a **timestamp**, and the words in an easy-to-read font. |

Try these:

| Do this | You should see |
|---|---|
| Press **Play** on the video | The line being spoken gets a **soft amber highlight** with an amber bar on its left, and the transcript scrolls along by itself. |
| Scroll the transcript while it plays | Auto-scroll stops so you can read, and a **Resume auto-scroll** button appears bottom-right. |
| Click a **timestamp** (like `0:21`) or a **slide picture** | The video jumps to that moment and plays. |
| Look at the line at **0:28**: "Professor, is memoization always top down?" | It's labeled **Speaker 2** (the student), not the lecturer. |
| Click **Exam moments** above the transcript | Only lines flagged **"Likely on exam"** (red) are shown. Click it again to show everything. |
| In the **Speakers** box, change "Lecturer" to `Professor` and press **Enter** | A "Saved" message appears bottom-right, and every line now says **Professor**. |
| Click **+ Course** next to the title, type `CS 161`, press **Enter** | The course tag appears as an amber pill, also on the library card. |
| Click **Export** | Download the transcript as plain text, Markdown, or subtitles (.srt). |

**Keyboard shortcuts:** `/` jumps to search · `Space` plays/pauses · `J` / `L` skip back/forward 10 seconds.

### Search

Type `what will be on the exam` in the top search bar and press **Enter**.
**You should see** results **grouped by lecture**. Each one has a time, who was speaking,
a snippet with the matching words **highlighted in amber**, and a **match strength**
("Strong match", "Good match"). Click a result: the lecture opens and plays from that exact
moment.

## Step 4: Add your own lecture

**Easiest:** drag your video file from File Explorer onto the drop zone in the Library (or
click **Add lecture** and then **browse**).

**For big files (over about 1 GB):** adding by path avoids copying the file.

1. In File Explorer, **Shift + right-click** the video and choose **Copy as path**.
2. In the app, open **Processing options** under the drop zone, paste the path into the
   path box (quotes are fine), and click **Process**.

**You should see** a new card with a thin **amber progress bar** and a status that changes
as it works:

| Status | What's happening | Time on a 4 GB laptop |
|---|---|---|
| Extracting audio… | pulling the sound out of the video | seconds |
| Transcribing… | writing out every word | the slow part: about **10–20 min per lecture hour** |
| Detecting speakers… | working out who said what | about **15–20 min per lecture hour** |
| Indexing… / Finding slides… / Flagging exam moments… | making it searchable | a minute or two |

When it finishes, the card turns into a normal lecture card you can click.
Processing the same file again is instant: each step remembers its results.

**Processing options** (under the drop zone) let you choose the transcription model
(`small.en` is more accurate but slower), add a course tag, turn speaker detection or
slide capture off to save time, or **re-run all steps**.

## If something goes wrong

| You see | Fix |
|---|---|
| `uv is not installed` or `FFmpeg is not installed` in the black window | Do step 1 again, close the window, then double-click the start file again. |
| Browser says "This site can't be reached" | The black window was closed or is still starting. Wait 30 seconds and refresh, or double-click the start file again. |
| A card shows a red error with a **Retry** button | Click **Retry**. If it fails again, the message says why, e.g. the file was moved. |
| "File not found" when adding by path | The path is wrong. Use **Copy as path** again. |
| The video won't play | Some MKV/HEVC files can't play in browsers. Search and the transcript still work. |
| A short question is labeled as the lecturer | Very short interjections can be missed. If you know how many people speak, run `uv run lecturelens ingest "your-file.mp4" --num-speakers 2 --force` in PowerShell from the project folder. |
| Search results seem off for a noisy recording | Transcription errors carry over (e.g. "knapsack" heard as "NAFSAQ"). Re-add the file with the `small.en` model and **Re-run all steps** ticked. |

## Where things are stored

- **Your processed lectures:** `C:\Users\<you>\LectureLensData` (set in the project's `.env` file).
- **Downloaded AI models:** `C:\Users\<you>\.cache` (about 240 MB in total).
- **The Python environment:** `C:\Users\<you>\.venvs\lecturelens`. It's kept out of OneDrive on purpose.

Deleting a lecture's folder in `LectureLensData` removes it from the app.
