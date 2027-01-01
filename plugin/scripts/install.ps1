# Copies the finished plugin to the folder where every DAW looks. Windows asks for permission first. Close the DAW before.
param([switch]$CopyOnly)
$ErrorActionPreference = 'Stop'
$name = 'Beat Deconstructor.vst3'; $from = (Resolve-Path "$PSScriptRoot\..\..\Plugin files\$name").Path; $to = "$env:CommonProgramFiles\VST3\$name"; $inside = "Contents\x86_64-win\$name"
if ($CopyOnly) {
    if (Test-Path "$to\$inside") { try { [IO.File]::Open("$to\$inside", 'Open', 'ReadWrite', 'None').Dispose() } catch { exit 2 } } # a DAW has it open
    New-Item -ItemType Directory -Force $to | Out-Null; Copy-Item "$from\*" $to -Recurse -Force; exit 0
}
Start-Process powershell.exe -Verb RunAs -WindowStyle Hidden -Wait -ArgumentList ('-NoProfile -ExecutionPolicy Bypass -File "{0}" -CopyOnly' -f $PSCommandPath)
if ((Test-Path "$to\$inside") -and (Get-FileHash "$to\$inside").Hash -eq (Get-FileHash "$from\$inside").Hash) { Write-Host 'Installed. Scan for new plugins in REAPER or FL Studio.' }
else { Write-Host 'Not installed. Close your DAW and try again.'; exit 1 }
