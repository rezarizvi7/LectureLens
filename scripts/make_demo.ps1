# Builds a ~78 s synthetic "lecture" for demos: two Windows TTS voices (professor + student)
# over three text slides. Windows only (System.Speech). Needs ffmpeg on PATH.
#
#   powershell -ExecutionPolicy Bypass -File scripts\make_demo.ps1 -OutDir C:\LectureLensData\recordings

param(
    [string]$OutDir = "$HOME\LectureLensData\recordings"
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force $OutDir | Out-Null
$work = Join-Path ([IO.Path]::GetTempPath()) ("lecturelens-demo-" + [guid]::NewGuid())
New-Item -ItemType Directory -Force $work | Out-Null

Add-Type -AssemblyName System.Speech
$lines = @(
    @('David', 'Good morning everyone. Today we are going to talk about dynamic programming, which is one of the most useful techniques in algorithm design.'),
    @('David', 'The key idea is that we break a problem into overlapping subproblems, and we store the answer to each subproblem so we never compute it twice.'),
    @('David', 'Make sure you know the difference between memoization and tabulation. This will be on the exam.'),
    @('Zira',  'Professor, is memoization always top down?'),
    @('David', 'Yes, good question. Memoization is top down recursion with a cache. Tabulation is bottom up, and we fill a table in order.'),
    @('David', 'Now let us look at the Fibonacci example on the next slide. Notice how the naive recursion repeats the same calls again and again.'),
    @('David', 'The running time drops from exponential to linear once we add the cache. That is a really important result, so remember it.'),
    @('Zira',  'Will the quiz cover the knapsack problem too?'),
    @('David', 'The quiz on Friday covers Fibonacci and knapsack. For homework, read chapter fifteen.')
)

$list = Join-Path $work "list.txt"
& ffmpeg -nostdin -loglevel error -y -f lavfi -i anullsrc=r=22050:cl=mono -t 1.2 (Join-Path $work "gap.wav")
$entries = @()
for ($i = 0; $i -lt $lines.Count; $i++) {
    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $synth.SelectVoice("Microsoft $($lines[$i][0]) Desktop")
    $part = Join-Path $work "part$i.wav"
    $synth.SetOutputToWaveFile($part)
    $synth.Speak($lines[$i][1])
    $synth.Dispose()
    $entries += "file 'part$i.wav'", "file 'gap.wav'"
}
Set-Content -Path $list -Value $entries -Encoding ascii
& ffmpeg -nostdin -loglevel error -y -f concat -safe 0 -i $list -ar 22050 -ac 1 (Join-Path $work "speech.wav")

$dur = [double](& ffprobe -v error -show_entries format=duration -of csv=p=0 (Join-Path $work "speech.wav"))
$t = [math]::Round($dur / 3, 2)
$font = "fontfile='C\:/Windows/Fonts/arial.ttf':fontcolor=white:fontsize=36:x=(w-tw)/2:y=(h-th)/2"
$out = Join-Path $OutDir "demo_lecture.mp4"
& ffmpeg -nostdin -loglevel error -y `
    -f lavfi -i "color=c=navy:s=640x360:r=15:d=$t,drawtext=text='Dynamic Programming':$font" `
    -f lavfi -i "color=c=darkgreen:s=640x360:r=15:d=$t,drawtext=text='Memoization vs Tabulation':$font" `
    -f lavfi -i "color=c=maroon:s=640x360:r=15:d=$t,drawtext=text='Fibonacci and Knapsack':$font" `
    -i (Join-Path $work "speech.wav") `
    -filter_complex "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]" -map "[v]" -map 3:a `
    -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest $out

Remove-Item -Recurse -Force $work
Write-Host "Wrote $out"
