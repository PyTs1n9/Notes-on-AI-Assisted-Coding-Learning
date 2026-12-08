param(
    [Parameter(Mandatory=$true)][string]$InputDocx,
    [Parameter(Mandatory=$true)][string]$OutputPdf
)
$app = $null
$doc = $null
try {
    try {
        $app = New-Object -ComObject Word.Application
    } catch {
        $app = New-Object -ComObject KWPS.Application
    }
    $app.Visible = $false
    $app.DisplayAlerts = 0
    $doc = $app.Documents.Open($InputDocx, $false, $true)
    $doc.ExportAsFixedFormat($OutputPdf, 17)
    Write-Output "EXPORTED $OutputPdf"
}
finally {
    if ($doc -ne $null) { $doc.Close($false) }
    if ($app -ne $null) { $app.Quit() }
    if ($doc -ne $null) { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($doc) }
    if ($app -ne $null) { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($app) }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
