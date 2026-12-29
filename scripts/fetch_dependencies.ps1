<#
.SYNOPSIS
    Fetches the pinned third-party dependencies into External/.

.DESCRIPTION
    JUCE   9.0.7   https://github.com/juce-framework/JUCE   (AGPLv3 or commercial JUCE 9 licence; see docs/ARCHITECTURE.md, "Licensing")
    Catch2 v3.16.1 https://github.com/catchorg/Catch2       (BSL-1.0, tests only)
    ONNX Runtime 1.24.4 with DirectML, from nuget.org       (MIT; opened at run time by the engine for files, never linked)

    The VST3 SDK headers used by the plugin client are the ones vendored inside JUCE.
#>
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$ext  = Join-Path $root 'External'
New-Item -ItemType Directory -Force -Path $ext | Out-Null

$deps = @(
    @{ Name = 'JUCE';   Url = 'https://github.com/juce-framework/JUCE.git'; Tag = '9.0.7'   },
    @{ Name = 'Catch2'; Url = 'https://github.com/catchorg/Catch2.git';     Tag = 'v3.16.1' }
)

foreach ($d in $deps) {
    $dest = Join-Path $ext $d.Name
    if (Test-Path (Join-Path $dest 'CMakeLists.txt')) {
        Write-Host "$($d.Name) already present in $dest"
        continue
    }
    Write-Host "Cloning $($d.Name) $($d.Tag) ..."
    git -c advice.detachedHead=false clone --depth 1 --branch $d.Tag $d.Url $dest
    if ($LASTEXITCODE -ne 0) { throw "git clone failed for $($d.Name)" }
}
$ort = Join-Path $ext 'onnxruntime'
if (Test-Path (Join-Path $ort 'onnxruntime.dll')) {
    Write-Host "ONNX Runtime already present in $ort"
}
else {
    Write-Host 'Downloading ONNX Runtime 1.24.4 (12 MB) ...'
    $package = Join-Path $ext 'onnxruntime.zip'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg' -OutFile $package
    $wanted = ([BitConverter]::ToString([Convert]::FromBase64String('ZjOyv495vhfVXoTJp2utRyn8ir1TFIvCj0B9JP8QZGBXS0oFx+lY7ZCZqSdnVShQX6EtxYi2T3VOtYXcmBTV4A=='))).Replace('-', '')
    if ((Get-FileHash -Algorithm SHA512 $package).Hash -ne $wanted) { Remove-Item $package; throw 'The ONNX Runtime package is not the expected one.' }
    $unpacked = Join-Path $ext 'onnxruntime.unpacked'
    Expand-Archive -Path $package -DestinationPath $unpacked -Force
    New-Item -ItemType Directory -Force -Path $ort | Out-Null
    Copy-Item -Recurse -Force (Join-Path $unpacked 'build\native\include') $ort
    foreach ($f in 'runtimes\win-x64\native\onnxruntime.dll', 'LICENSE', 'ThirdPartyNotices.txt') { Copy-Item -Force (Join-Path $unpacked $f) $ort }
    Remove-Item -Recurse -Force $unpacked, $package
}
Write-Host 'Dependencies ready.'
