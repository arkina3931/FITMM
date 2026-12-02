param(
    [string]$OutputPath = "artifacts\prism_stage6_merged.zip"
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$workspace = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$resolvedOutput = [System.IO.Path]::GetFullPath((Join-Path $workspace $OutputPath))
if (-not $resolvedOutput.StartsWith($workspace + [System.IO.Path]::DirectorySeparatorChar)) {
    throw "OutputPath must stay inside the workspace: $resolvedOutput"
}

$outputDirectory = Split-Path -Parent $resolvedOutput
New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null

$zipStream = [System.IO.File]::Open(
    $resolvedOutput,
    [System.IO.FileMode]::Create,
    [System.IO.FileAccess]::ReadWrite,
    [System.IO.FileShare]::None
)
$archive = New-Object System.IO.Compression.ZipArchive(
    $zipStream,
    [System.IO.Compression.ZipArchiveMode]::Create,
    $false
)
$entryNames = New-Object System.Collections.Generic.List[string]

function Add-WorkspaceFile {
    param(
        [Parameter(Mandatory = $true)][string]$RelativePath,
        [string]$EntryPath
    )

    $source = Join-Path $workspace $RelativePath
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        throw "Missing package input: $RelativePath"
    }
    if (-not $EntryPath) {
        $EntryPath = "project/" + ($RelativePath -replace "\\", "/")
    }

    $entry = $archive.CreateEntry($EntryPath, [System.IO.Compression.CompressionLevel]::Optimal)
    $entryStream = $entry.Open()
    $sourceStream = [System.IO.File]::OpenRead($source)
    try {
        $sourceStream.CopyTo($entryStream)
    }
    finally {
        $sourceStream.Dispose()
        $entryStream.Dispose()
    }
    $entryNames.Add($EntryPath)
}

function Add-DirectoryFiles {
    param(
        [Parameter(Mandatory = $true)][string]$RelativeDirectory,
        [string]$Filter = "*"
    )

    $directory = Join-Path $workspace $RelativeDirectory
    Get-ChildItem -LiteralPath $directory -Recurse -File -Filter $Filter |
        Where-Object { $_.FullName -notmatch "__pycache__|\\.ipynb_checkpoints\\" } |
        ForEach-Object {
            $relative = $_.FullName.Substring($workspace.Length + 1)
            Add-WorkspaceFile -RelativePath $relative
        }
}

try {
    $rootFiles = @("README.md", "environment.txt", "environment.yaml")
    foreach ($file in $rootFiles) {
        Add-WorkspaceFile -RelativePath $file
    }

    $entryFiles = @(
        "src\main.py",
        "src\infer.py",
        "src\run_prism_final.sh",
        "src\run_prism_ablations.sh",
        "src\run_prism_spectral_ablations.sh",
        "src\run_exp.sh"
    )
    foreach ($file in $entryFiles) {
        Add-WorkspaceFile -RelativePath $file
    }

    $modelFiles = @(
        "src\models\prism.py",
        "src\models\prism_wo_m1.py",
        "src\models\prism_wo_m2.py",
        "src\models\prism_wo_m3.py",
        "src\models\prism_wo_m4.py",
        "src\models\prism_freq_diffusion.py",
        "src\models\prism_freq_ppr.py",
        "src\models\prism_freq_bernstein.py",
        "src\models\fitmm.py",
        "src\models\prototype_flow.py",
        "src\models\niche_slots.py",
        "src\models\flow_speed.py",
        "src\models\modules\__init__.py",
        "src\models\modules\graph_wavelet.py"
    )
    foreach ($file in $modelFiles) {
        Add-WorkspaceFile -RelativePath $file
    }
    foreach ($stage in 1..6) {
        Add-WorkspaceFile -RelativePath "src\models\prism_stage$stage.py"
        Add-WorkspaceFile -RelativePath "src\configs\model\PRISM_STAGE$stage.yaml"
    }

    Add-WorkspaceFile -RelativePath "src\configs\model\PRISM.yaml"
    Add-WorkspaceFile -RelativePath "src\configs\model\FITMM.yaml"
    Add-WorkspaceFile -RelativePath "src\configs\overall.yaml"
    Add-WorkspaceFile -RelativePath "src\configs\mg.yaml"
    Add-DirectoryFiles -RelativeDirectory "src\configs\dataset" -Filter "*.yaml"
    Add-DirectoryFiles -RelativeDirectory "src\common" -Filter "*.py"
    Add-DirectoryFiles -RelativeDirectory "src\losses" -Filter "*.py"
    Add-DirectoryFiles -RelativeDirectory "src\utils" -Filter "*.py"
    Add-DirectoryFiles -RelativeDirectory "preprocessing"
    Add-DirectoryFiles -RelativeDirectory "docs\prism_stage6"
    Add-DirectoryFiles -RelativeDirectory "docs\superpowers"
    Add-WorkspaceFile -RelativePath "tests\__init__.py"
    Add-WorkspaceFile -RelativePath "tests\test_prism_consolidation.py"
    Add-WorkspaceFile -RelativePath "tests\test_prism_ablations.py"
    Add-WorkspaceFile -RelativePath "tests\test_prism_spectral_ablations.py"
    Add-WorkspaceFile -RelativePath "tools\package_prism_stage6.ps1"

    $baselineEntryPath = "project/reference/baseline_prism.py"
    $git = (Get-Command git).Source
    $startInfo = New-Object System.Diagnostics.ProcessStartInfo
    $startInfo.FileName = $git
    $startInfo.Arguments = "show HEAD:src/models/prism.py"
    $startInfo.WorkingDirectory = $workspace
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.CreateNoWindow = $true
    $process = [System.Diagnostics.Process]::Start($startInfo)
    $baselineEntry = $archive.CreateEntry(
        $baselineEntryPath,
        [System.IO.Compression.CompressionLevel]::Optimal
    )
    $baselineStream = $baselineEntry.Open()
    try {
        $process.StandardOutput.BaseStream.CopyTo($baselineStream)
    }
    finally {
        $baselineStream.Dispose()
    }
    $gitError = $process.StandardError.ReadToEnd()
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) {
        throw "git show failed while packaging baseline: $gitError"
    }
    $entryNames.Add($baselineEntryPath)

    $manifestPath = "project/MANIFEST.txt"
    $manifestEntry = $archive.CreateEntry($manifestPath, [System.IO.Compression.CompressionLevel]::Optimal)
    $manifestStream = $manifestEntry.Open()
    $writer = New-Object System.IO.StreamWriter(
        $manifestStream,
        (New-Object System.Text.UTF8Encoding($false))
    )
    try {
        @($entryNames + $manifestPath) | Sort-Object | ForEach-Object { $writer.WriteLine($_) }
    }
    finally {
        $writer.Dispose()
    }
}
finally {
    $archive.Dispose()
    $zipStream.Dispose()
}

$zip = [System.IO.Compression.ZipFile]::OpenRead($resolvedOutput)
try {
    [PSCustomObject]@{
        Path = $resolvedOutput
        Entries = $zip.Entries.Count
        Bytes = (Get-Item -LiteralPath $resolvedOutput).Length
    }
}
finally {
    $zip.Dispose()
}
