# charport.ps1: runs charport.py under WSL from Windows (same arguments; Windows paths are fine).
#   .\charport.ps1 mods\hardys.json -source-iso "F:\...\SvR 2009.iso" -wwe13 "E:\...\wwe13_game" -ptools "E:\...\ptools6" -work "E:\...\charport" -zip
$py = (wsl wslpath -a ($PSScriptRoot -replace '\\', '/') ).Trim() + '/charport.py'
$rest = @()
foreach ($a in $args) {
    if ($a -is [string] -and $a -match '^-[a-z]') { $rest += '-' + $a } else { $rest += [string]$a }
}
if ($rest.Count -gt 0 -and $rest[0] -notmatch '^([A-Za-z]:|/|-)') {
    $rest[0] = (wsl wslpath -a ((Join-Path $PSScriptRoot $rest[0]) -replace '\\', '/')).Trim()
}
wsl python3 -I $py @rest
