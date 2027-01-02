param([Parameter(Mandatory=$true)][string]$Archive)
# Keep only the 1st record columns specified by NCES. No raw extract is saved.
$ErrorActionPreference="Stop"
$zip=[IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $Archive).ProviderPath)
try {
    if($zip.Entries.Count -ne 1 -or $zip.Entries[0].Name -ine "childk5p.dat"){throw "archive structure"}
    $r=[IO.StreamReader]::new($zip.Entries[0].Open(),[Text.Encoding]::ASCII,$false,1048576)
    $rows=0
    while($null -ne ($line=$r.ReadLine())){
        if($rows%27 -eq 0){
            [Console]::WriteLine($line.Substring(0,8)+$line.Substring(23,36)+$line.Substring(1697,18)+$line.Substring(1866,72))
        }
        $rows++
    }
    if($rows -ne 18174*27){throw "record count"}
} finally {
    if($r){$r.Dispose()}
    $zip.Dispose()
}
