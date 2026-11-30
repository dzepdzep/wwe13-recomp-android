# Extracts files from an Xbox 360 ISO. Reads only - the ISO is never modified.
#   (no args)        default.xex + iso_filelist.txt next to the script
#   -Set boot        startup set (~1.3 GB) into .\game
#   -Set all         every file (~5.7 GB) into .\game
param([string]$IsoPath, [ValidateSet('xex','boot','all','match')][string]$Set = 'xex', [string]$Match = '', [string]$Out = '')

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $IsoPath) {
    $iso = Get-ChildItem -LiteralPath $here -Filter *.iso | Select-Object -First 1
    if (-not $iso) { throw "No .iso file found next to this script." }
    $IsoPath = $iso.FullName
}
Write-Host "ISO: $IsoPath"

$fs = [System.IO.File]::Open($IsoPath, 'Open', 'Read', 'Read')
$br = New-Object System.IO.BinaryReader($fs)

function Read-At([long]$off, [int]$len) {
    $fs.Position = $off
    return $br.ReadBytes($len)
}

# Find the XDVDFS game partition (plain XISO, XGD1, XGD2, XGD3)
$magic = 'MICROSOFT*XBOX*MEDIA'
$base = $null
foreach ($cand in @(0L, 0x18300000L, 0xFD90000L, 0x2080000L)) {
    if ($cand + 0x10000 + 20 -gt $fs.Length) { continue }
    $m = [System.Text.Encoding]::ASCII.GetString((Read-At ($cand + 0x10000) 20))
    if ($m -eq $magic) { $base = $cand; break }
}
if ($null -eq $base) { throw "XDVDFS header not found - is this an Xbox 360 ISO?" }
Write-Host ("Game partition at 0x{0:X}" -f $base)

$vd = Read-At ($base + 0x10000) 28
$rootSector = [BitConverter]::ToUInt32($vd, 20)
$rootSize   = [BitConverter]::ToUInt32($vd, 24)

$files = New-Object System.Collections.Generic.List[object]

function Walk-Dir([long]$sector, [long]$size, [string]$prefix) {
    if ($size -le 0) { return }
    $data = Read-At ($base + $sector * 2048) ([int]$size)
    $stack = New-Object System.Collections.Generic.Stack[int]
    $stack.Push(0)
    $seen = @{}
    while ($stack.Count -gt 0) {
        $o = $stack.Pop()
        if ($o + 14 -gt $data.Length -or $seen.ContainsKey($o)) { continue }
        $seen[$o] = $true
        $left  = [BitConverter]::ToUInt16($data, $o)
        $right = [BitConverter]::ToUInt16($data, $o + 2)
        if ($left -eq 0xFFFF -and $right -eq 0xFFFF) { continue }
        $start = [BitConverter]::ToUInt32($data, $o + 4)
        $len   = [BitConverter]::ToUInt32($data, $o + 8)
        $attr  = $data[$o + 12]
        $nlen  = $data[$o + 13]
        $name  = [System.Text.Encoding]::ASCII.GetString($data, $o + 14, $nlen)
        $path  = if ($prefix) { "$prefix\$name" } else { $name }
        if ($attr -band 0x10) {
            Walk-Dir $start $len $path
        } else {
            $files.Add([pscustomobject]@{ Path = $path; Sector = [long]$start; Size = [long]$len })
        }
        if ($left)  { $stack.Push([int]$left * 4) }
        if ($right) { $stack.Push([int]$right * 4) }
    }
}

Walk-Dir $rootSector $rootSize ''

$sorted = $files | Sort-Object Path
$listPath = Join-Path $here 'iso_filelist.txt'
$sorted | ForEach-Object { "{0,14}  {1}" -f $_.Size, $_.Path } | Set-Content -LiteralPath $listPath -Encoding UTF8
Write-Host "Found $($files.Count) files - list saved to iso_filelist.txt"

function Extract([object]$f, [string]$dest) {
    $out = [System.IO.File]::Create($dest)
    try {
        $fs.Position = $base + $f.Sector * 2048
        $remaining = $f.Size
        $buf = New-Object byte[] (4MB)
        while ($remaining -gt 0) {
            $n = $fs.Read($buf, 0, [int][Math]::Min($buf.Length, $remaining))
            if ($n -le 0) { throw "Unexpected end of ISO" }
            $out.Write($buf, 0, $n)
            $remaining -= $n
        }
    } finally { $out.Close() }
}

if ($Set -eq 'xex') {
    $xex = $files | Where-Object { $_.Path -ieq 'default.xex' } | Select-Object -First 1
    if (-not $xex) { throw "default.xex not found in the ISO root." }
    $dest = Join-Path $here 'default.xex'
    Extract $xex $dest
    Write-Host "Extracted default.xex ($($xex.Size) bytes)"
} else {
    if ($Set -eq 'match') {
        $pick = $files | Where-Object { $_.Path -match $Match }
    } elseif ($Set -eq 'all') {
        $pick = $files
    } else {
        # Boot set: root files, top-level pac archives, menus, system sounds, intro movies.
        $pick = $files | Where-Object {
            ($_.Path -notmatch '\\') -or
            ($_.Path -match '^pac\\[^\\]+$') -or
            ($_.Path -match '^pac\\menu\\') -or
            ($_.Path -match '^pac\\evtdsc\\') -or
            ($_.Path -ieq 'sound\System.pck') -or
            ($_.Path -match '^movies\\[^\\]+$')
        }
    }
    $outRoot = if ($Out) { $Out } else { Join-Path $here 'game' }
    $total = ($pick | Measure-Object -Property Size -Sum).Sum
    Write-Host ("Extracting {0} files ({1:N1} GB) into {2}" -f $pick.Count, ($total / 1GB), $outRoot)
    $done = 0L; $i = 0
    foreach ($f in $pick) {
        $i++
        $dest = Join-Path $outRoot $f.Path
        $dir = Split-Path -Parent $dest
        if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
        if ((Test-Path -LiteralPath $dest) -and ((Get-Item -LiteralPath $dest).Length -eq $f.Size)) {
            $done += $f.Size; continue   # already extracted
        }
        Extract $f $dest
        $done += $f.Size
        Write-Progress -Activity "Extracting game files" -Status ("{0}/{1}  {2}" -f $i, $pick.Count, $f.Path) -PercentComplete ([int](100 * $done / [Math]::Max($total, 1)))
    }
    Write-Progress -Activity "Extracting game files" -Completed
    Write-Host "Extracted $($pick.Count) files."
}

$br.Close(); $fs.Close()
Write-Host "Done."
