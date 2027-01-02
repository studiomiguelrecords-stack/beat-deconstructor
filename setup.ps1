# Puts the engine of Beat Deconstructor on this PC and installs the plugin. Run it again to repair, or to update yt-dlp.
param([string] $To = "$env:LOCALAPPDATA\Beat Deconstructor\engine", [switch] $Yes, [switch] $NoPlugin)
$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$uvVersion = '0.14.0'
$tmp = Join-Path $env:TEMP ('beatdecon-setup-' + [guid]::NewGuid().ToString('N'))

function Get-Web($url, $file) { & curl.exe -fL --retry 3 --progress-bar -o $file $url; if ($LASTEXITCODE) { throw "Could not download $url" } }
function Get-Sum($file) { (Get-FileHash $file -Algorithm SHA256).Hash.ToLower() }
function Test-Sum($file, $list, $name) {
    $line = Get-Content $list | Where-Object { ($_ -split '\s+\*?', 2)[1] -eq $name } | Select-Object -First 1
    if (-not $line -or (Get-Sum $file) -ne ($line -split '\s+')[0].ToLower()) { throw "$name did not arrive whole. Run Setup again." }
}
function Get-Model($url, $file, $sum) {
    if ((Test-Path $file) -and (Get-Sum $file) -eq $sum) { return }
    Get-Web $url "$file.part"
    if ((Get-Sum "$file.part") -ne $sum) { Remove-Item "$file.part"; throw "$(Split-Path $file -Leaf) is not the tested model. Setup stopped." }
    Move-Item "$file.part" $file -Force
}
# pip and not uv for the packages: a virus scanner can stop uv when it moves the big PyTorch folder
function Invoke-Pip { & $python -I -m pip install --no-cache-dir --disable-pip-version-check --no-warn-script-location --resume-retries 5 --timeout 60 @args | Where-Object { $_ -match '^(Downloading|Successfully|ERROR)' } | ForEach-Object { Write-Host "  $($_ -replace '^(.{110}).*', '$1...')" }; if ($LASTEXITCODE) { throw 'A part could not be installed. Check the internet and run Setup again.' } }
function Invoke-Uv { & "$tmp\uv.exe" @args; if ($LASTEXITCODE) { throw 'A part could not be installed. Check the internet and run Setup again.' } }

try {
    $card = [bool] (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)
    Write-Host "`nBeat Deconstructor setup`n"
    Write-Host "Folder: $To"
    Write-Host ("Downloads about {0} GB from the makers' own pages: Python, PyTorch, yt-dlp, ffmpeg, deno, Transformers and the models BS-RoFormer SW, YourMT3+ and dettato." -f $(if ($card) { '5' } else { '2.5' }))
    Write-Host 'The makers of the splitter model state no licence for it. Use it for yourself; do not sell it or pass it on.'
    Write-Host $(if ($card) { 'NVIDIA card found: it will be used when it has enough free memory.' } else { 'No NVIDIA card found: it works, but takes 15 to 20 minutes for every minute of music.' })
    if (-not $Yes -and (Read-Host "`nContinue? (y/n)") -notmatch '^[yY]') { Write-Host 'Nothing was changed.'; exit 1 }
    $drive = New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($To)); if (-not (Test-Path "$To\env") -and $drive.AvailableFreeSpace -lt 10GB) { throw 'Setup needs 10 GB of free space.' }
    New-Item -ItemType Directory -Force $tmp, "$To\bin", "$To\models" | Out-Null

    Write-Host "`n1/5 Engine"
    Copy-Item "$PSScriptRoot\engine\run.py", "$PSScriptRoot\engine\requirements.txt", "$PSScriptRoot\engine\beatdecon" $To -Recurse -Force
    'drums.py', 'drums.npz', 'judge.py', 'judge.npz' | ForEach-Object { Remove-Item "$To\beatdecon\$_" -Force -ErrorAction SilentlyContinue }      # left from version 2
    if (-not (Test-Path "$To\sound folders.txt")) { Copy-Item "$PSScriptRoot\engine\sound folders.txt" $To }

    Write-Host '2/5 Python and PyTorch (the biggest part: 10 to 20 minutes, often with nothing moving here)'
    $uv = "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-x86_64-pc-windows-msvc.zip"
    Get-Web $uv "$tmp\uv.zip"; Get-Web "$uv.sha256" "$tmp\uv.sum"; Test-Sum "$tmp\uv.zip" "$tmp\uv.sum" 'uv-x86_64-pc-windows-msvc.zip'; Expand-Archive "$tmp\uv.zip" $tmp -Force
    $env:UV_PYTHON_INSTALL_DIR = "$To\python"; $env:UV_CACHE_DIR = "$tmp\cache"; $env:UV_LINK_MODE = 'copy'; $python = "$To\env\Scripts\python.exe"
    if (-not (Test-Path $python)) { Invoke-Uv venv --quiet --seed --python 3.12 --managed-python "$To\env" }
    Invoke-Pip --index-url "https://download.pytorch.org/whl/$(if ($card) { 'cu126' } else { 'cpu' })" 'torch==2.14.1'
    Invoke-Pip -r "$To\requirements.txt"

    Write-Host '3/5 yt-dlp, ffmpeg and deno'
    $y = 'https://github.com/yt-dlp/yt-dlp/releases/latest/download'
    Get-Web "$y/yt-dlp.exe" "$tmp\yt-dlp.exe"; Get-Web "$y/SHA2-256SUMS" "$tmp\y.sum"; Test-Sum "$tmp\yt-dlp.exe" "$tmp\y.sum" 'yt-dlp.exe'; Copy-Item "$tmp\yt-dlp.exe" "$To\bin" -Force
    if (-not (Test-Path "$To\bin\ffmpeg.exe")) {
        $f = 'https://github.com/yt-dlp/FFmpeg-Builds/releases/download/latest'; $z = 'ffmpeg-master-latest-win64-gpl.zip'
        Get-Web "$f/$z" "$tmp\$z"; Get-Web "$f/checksums.sha256" "$tmp\f.sum"; Test-Sum "$tmp\$z" "$tmp\f.sum" $z; Expand-Archive "$tmp\$z" "$tmp\ffmpeg" -Force
        Get-ChildItem "$tmp\ffmpeg" -Recurse -Include ffmpeg.exe, ffprobe.exe | Copy-Item -Destination "$To\bin" -Force
    }

    if (-not (Test-Path "$To\bin\js\deno.exe")) {                     # helps when YouTube refuses the first try
        $j = 'https://github.com/denoland/deno/releases/latest/download/deno-x86_64-pc-windows-msvc.zip'
        Get-Web $j "$tmp\deno.zip"; Get-Web "$j.sha256sum" "$tmp\j.sum"
        if ((Get-Content "$tmp\j.sum" -Raw) -notmatch (Get-Sum "$tmp\deno.zip")) { throw 'deno did not arrive whole. Run Setup again.' }
        Expand-Archive "$tmp\deno.zip" "$To\bin\js" -Force
    }

    Write-Host '4/5 The splitter model (700 MB) and the networks that write down notes, YourMT3+ (190 and 760 MB) and dettato (100 MB)'
    Get-Model 'https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt' "$To\models\BS-Rofo-SW-Fixed.ckpt" '24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e'
    Get-Model 'https://github.com/studiomiguelrecords-stack/beat-deconstructor/releases/download/v3.0.0/yourmt3.pt' "$To\models\yourmt3.pt" '3191f74a74d8897beaf6470f1665cdb182969ba6d308eba7b1a78883c00be0bb'
    if (-not (Test-Path "$To\models\yourmt3-shifted.pt")) {          # its sister comes as a training file; only the 190 MB that listen are kept
        Get-Model 'https://huggingface.co/spaces/mimbres/YourMT3/resolve/5e66c1ea173a8186e0d20432b841d3180cc015b5/amt/logs/2024/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2/checkpoints/model.ckpt' "$tmp\shifted.ckpt" '7427055b51c3c8c86f6a35493cf0741d8db29186052055b59193590a82e6ec01'
        & $python -I "$To\run.py" shrink "$tmp\shifted.ckpt" | Out-Null
        if (-not (Test-Path "$To\models\yourmt3-shifted.pt")) { throw 'The second YourMT3+ network could not be unpacked. Run Setup again.' }
        Remove-Item "$tmp\shifted.ckpt"
    }
    foreach ($d in 'dettato', 'dettato-drums', 'dettato-evidence') { New-Item -ItemType Directory -Force "$To\models\dettato\$d" | Out-Null }
    Get-Model 'https://huggingface.co/kobimusic/dettato/resolve/a0d1e354d282c4ed458b83b287065587979b053e/config.json' "$To\models\dettato\dettato\config.json" 'd56621d0485d9372c96a5a49279217bed7848b3a6c0290af44caf9f63facb0ff'
    Get-Model 'https://huggingface.co/kobimusic/dettato/resolve/a0d1e354d282c4ed458b83b287065587979b053e/model.safetensors' "$To\models\dettato\dettato\model.safetensors" '696d22c5341c6e3df1bdb5670cb7945b65aa36f06811dfa5dfe73dc06cd53be5'
    Get-Model 'https://huggingface.co/kobimusic/dettato-drums/resolve/97801f2328e32e4c87b12586aa81121f62cacacb/config.json' "$To\models\dettato\dettato-drums\config.json" '99e1e546a015c9527cde1e58d52e0a6f00ba41f375c685604abd54dd4a0b61e2'
    Get-Model 'https://huggingface.co/kobimusic/dettato-drums/resolve/97801f2328e32e4c87b12586aa81121f62cacacb/model.safetensors' "$To\models\dettato\dettato-drums\model.safetensors" 'fbdf6243f721dc2e445270671a9361104028d331b6b9d4641ce24102cdef9613'
    Get-Model 'https://huggingface.co/kobimusic/dettato-evidence/resolve/5633f28ee330a48bc31bdd3f9f98bb1a71206141/config.json' "$To\models\dettato\dettato-evidence\config.json" '5052292c6442556ffc86a849842b227f8a78a31580caa69b63057b2462c769cd'
    Get-Model 'https://huggingface.co/kobimusic/dettato-evidence/resolve/5633f28ee330a48bc31bdd3f9f98bb1a71206141/model.safetensors' "$To\models\dettato\dettato-evidence\model.safetensors" '25f06767a6ad72a9d409701b11ae500bd54622b3d7ddde8dd51152a148a3833a'

    Write-Host '5/5 Check'
    $said = & $python -I "$To\run.py" check | Select-Object -Last 1
    if ($said -notmatch '"done"') { throw "The engine does not start: $said" }
    Write-Host 'The engine works.'
    if (-not $NoPlugin) { Write-Host 'Installing the plugin. Close your DAW and say yes to Windows.'; & "$PSScriptRoot\plugin\scripts\install.ps1" }
} catch { Write-Host "`nSetup stopped: $($_.Exception.Message)" -ForegroundColor Yellow; exit 1 }
finally { if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue } }
