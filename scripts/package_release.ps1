<#
.SYNOPSIS
    Packages the Release build into the distributable archive under dist/.

.DESCRIPTION
    Produces, for version X.Y.Z:
      ZYGOTE-VOICE-vX.Y.Z-windows-x64-VST3.zip   "ZYGOTE VOICE.vst3" bundle + LICENSE + notices + INSTALL.txt
      SHA256SUMS.txt                                (LF line endings, as sha256sum -c expects)
    The version is read from the top-level CMakeLists.txt and checked against the VST3 moduleinfo.json.
#>
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

$cmake = Get-Content (Join-Path $root 'CMakeLists.txt') -Raw
if ($cmake -notmatch 'VERSION\s+(\d+\.\d+\.\d+)') { throw 'Cannot read the project version from CMakeLists.txt' }
$version = $matches[1]

$art = Join-Path $root 'build\release\Source\ZygoteVoice_artefacts\Release'
$vst3 = Join-Path $art 'VST3\ZYGOTE VOICE.vst3'
if (-not (Test-Path $vst3)) { throw "Missing build artefact: $vst3 (run scripts\build.ps1 first)" }

$moduleInfo = Get-Content (Join-Path $vst3 'Contents\Resources\moduleinfo.json') -Raw
if ($moduleInfo -notmatch [regex]::Escape("""Version"": ""$version""")) { throw "moduleinfo.json does not report version $version" }

$dist = Join-Path $root 'dist'
if (Test-Path $dist) { Remove-Item -Recurse -Force $dist }
New-Item -ItemType Directory -Path $dist | Out-Null

foreach ($f in 'Contents\x86_64-win\onnxruntime.dll', 'Contents\Resources\Licences\ONNX Runtime.txt', 'Contents\Resources\Licences\WebRTC voice detector.txt', 'Contents\Resources\Licences\SwiftF0.txt') {
    if (-not (Test-Path (Join-Path $vst3 $f))) { throw "The bundle lacks $f (run scripts\build.ps1 again)" }
}
# The tables say where the networks lie: every one has to name an address, or nobody could load it.
foreach ($n in 'walker', 'restorer', 'restorer_told', 'live', 'live_restorer', 'quick', 'quick_restorer', 'bigvgan', 'rmvpe', 'scribe_ear', 'contentvec', 'contentvec_old', 'fcpe', 'crepe', 'spin', 'spin_v2', 'hubert_zh', 'hubert_ja', 'hubert_ko') {
    $table = Join-Path $root "Models\large\$n.txt"
    if (-not (Test-Path $table)) { throw "There is no table for the network $n in Models\large" }
    if ((Get-Content $table -Raw) -notmatch "(?m)^url\thttps://") { throw "The table of $n names no address: such a build could not load it and must not be released." }
}

$install = @"
ZYGOTE VOICE $version - voice conversion, voice cloning and vocal identity
https://github.com/ZygoteCode/ZYGOTE-VOICE

VST3 installation (Windows 10/11 x64)
1. Copy the whole "ZYGOTE VOICE.vst3" folder to
   C:\Program Files\Common Files\VST3\
   (administrator rights are required for that folder).
2. Rescan plug-ins in your host. The plug-in appears as "ZYGOTE VOICE" by "ZygoteCode",
   category Fx | Pitch Shift. Layouts: stereo -> stereo, mono -> stereo, mono -> mono.

   onnxruntime.dll inside the bundle has to stay where it is: the engine for files needs it.
   Everything in one place: put the bundle into a folder of its own, and a folder "Networks" beside it. The
   plug-in then keeps its networks, settings and voices of RVC there instead of in your documents.

First steps
- Page FILE: load the networks with their buttons, one after the other. The plug-in shows what is loaded, from where, how large it is and under which licence, and checks
  it by its fingerprint. All of them take about 7 GB on the disk; without the one that writes down the words, 4 GB.
- Page VOICES: press NEW VOICE, add recordings of a voice that you may use, MAKE THE VOICE. Ten seconds are enough to begin.
- The voice becomes Target A. Speak or sing: the natural engine opens in about twenty seconds.
- Page RVC: add a voice that was trained with RVC or Applio (.pth, and its .index), LOAD WHAT IS NEEDED (600 MB), then USE LIVE or CONVERT FILES.
- Page RESTORE, or Restoration together with a file on the page FILE: a bad recording is said anew by its own voice. Press READ THE WORDS and correct them: that helps most.

What it needs
- Live: a graphics card with DirectX 12 and 4 GB or more, at least as fast as an RTX 2060. Latency is reported to the host; it depends on the card (page CHAIN).
- Files: the same card, or the processor alone, which is much slower.

Notes
- Everything runs on your computer. Nothing is sent anywhere.
- Converted files say so in their metadata. Voices need the consent of their speaker.
- The binaries are not code-signed. No Visual C++ redistributable is required.
- Licence: GNU Affero General Public License v3.0 (LICENSE). The complete corresponding source code
  is available at https://github.com/ZygoteCode/ZYGOTE-VOICE (tag v$version).
  Third-party components: THIRD_PARTY_NOTICES.md.
"@

$stage = Join-Path $dist 'stage'
New-Item -ItemType Directory -Path $stage | Out-Null
Copy-Item -Recurse -Path $vst3 -Destination $stage
Copy-Item (Join-Path $root 'LICENSE') $stage
Copy-Item (Join-Path $root 'THIRD_PARTY_NOTICES.md') $stage
Set-Content -Path (Join-Path $stage 'INSTALL.txt') -Value $install -Encoding ascii
$zip = Join-Path $dist "ZYGOTE-VOICE-v$version-windows-x64-VST3.zip"
# bsdtar (tar.exe, built into Windows 10/11) writes standard '/' separators in the archive.
$names = @(Get-ChildItem $stage | ForEach-Object { $_.Name })
& "$env:SystemRoot\System32\tar.exe" -a -c -f $zip -C $stage @names
if ($LASTEXITCODE -ne 0) { throw "tar failed for $zip" }
Remove-Item -Recurse -Force $stage

$line = '{0}  {1}' -f (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower(), (Split-Path -Leaf $zip)
[System.IO.File]::WriteAllText((Join-Path $dist 'SHA256SUMS.txt'), "$line`n", (New-Object System.Text.UTF8Encoding $false))

Write-Host "Packaged ZYGOTE VOICE ${version}:"
Get-ChildItem $dist | ForEach-Object { '{0,-52} {1,10:N0} bytes' -f $_.Name, $_.Length }
