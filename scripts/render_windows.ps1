$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$reportDir = Join-Path $root 'deliverables\report'
$pptDir = Join-Path $root 'deliverables\presentation'
$renderDir = Join-Path $root 'work\slide_render'
New-Item -ItemType Directory -Force -Path $renderDir | Out-Null
# Native Office document APIs provide actual Windows layout; no GUI input or personal files.
foreach ($file in Get-ChildItem -LiteralPath $reportDir -Filter '*.docx') {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $word.AutomationSecurity = 3
    try {
        $document = $word.Documents.Open($file.FullName, $false, $true)
        try {
            $pdf = [IO.Path]::ChangeExtension($file.FullName, '.pdf')
            $document.ExportAsFixedFormat($pdf, 17)
            Write-Output ($file.Name + ' pages=' + $document.ComputeStatistics(2))
        } finally {
            try { $document.Close(0) } catch [System.Runtime.InteropServices.COMException] { Write-Verbose 'Word closed its hidden document after PDF export.' }
        }
    } finally {
        try { if($word.Documents.Count -eq 0) { $word.Quit() } } catch [System.Runtime.InteropServices.COMException] { Write-Verbose 'Word already closed after export.' }
    }
}
$powerpoint = New-Object -ComObject PowerPoint.Application
try {
    foreach ($file in Get-ChildItem -LiteralPath $pptDir -Filter '*.pptx') {
        $presentation = $powerpoint.Presentations.Open($file.FullName, -1, 0, 0)
        try {
            $presentation.SaveAs([IO.Path]::ChangeExtension($file.FullName,'.pdf'),32)
            $presentation.Export($renderDir,'PNG',1600,900)
            Write-Output ($file.Name + ' slides=' + $presentation.Slides.Count)
        } finally { try { $presentation.Close() } catch [System.Runtime.InteropServices.COMException] { Write-Verbose 'Presentation closed after export.' } }
    }
} finally {
    try { if($powerpoint.Presentations.Count -eq 0) { $powerpoint.Quit() } } catch [System.Runtime.InteropServices.COMException] { Write-Verbose 'PowerPoint already closed after export.' }
}
