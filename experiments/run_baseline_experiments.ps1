param(
    [string]$ExePath = ".\out\build\x64-Debug\baseline_kmeans.exe",
    [string]$InputCsv = ".\processed\cleaned_kmeans_input.csv",
    [string]$MetricsCsv = ".\experiments\baseline_metrics.csv",
    [string]$SummaryCsv = ".\experiments\baseline_metrics_summary.csv",
    [int]$Repeats = 3
)

$ErrorActionPreference = "Stop"

if (!(Test-Path $ExePath)) {
    throw "Executable not found: $ExePath"
}

if (!(Test-Path $InputCsv)) {
    throw "Input CSV not found: $InputCsv"
}

$metricsDir = Split-Path -Parent $MetricsCsv
if ($metricsDir) {
    New-Item -ItemType Directory -Force -Path $metricsDir | Out-Null
}

if (Test-Path $MetricsCsv) {
    Remove-Item $MetricsCsv
}

$cases = @(
    @{ Tag = "sample_50000_k4"; Limit = 50000; K = 4; MaxIter = 100; Tol = "1e-4"; Seed = 42 },
    @{ Tag = "sample_100000_k4"; Limit = 100000; K = 4; MaxIter = 100; Tol = "1e-4"; Seed = 42 },
    @{ Tag = "full_209306_k4"; Limit = 0; K = 4; MaxIter = 100; Tol = "1e-4"; Seed = 42 },
    @{ Tag = "full_209306_k5"; Limit = 0; K = 5; MaxIter = 100; Tol = "1e-4"; Seed = 42 }
)

foreach ($case in $cases) {
    foreach ($runIndex in 1..$Repeats) {
        $tag = "{0}_run{1}" -f $case.Tag, $runIndex
        Write-Host ("Running {0}" -f $tag)

        & $ExePath `
            --input $InputCsv `
            --k $case.K `
            --max-iter $case.MaxIter `
            --tol $case.Tol `
            --seed $case.Seed `
            --limit $case.Limit `
            --metrics-out $MetricsCsv `
            --tag $tag

        if ($LASTEXITCODE -ne 0) {
            throw "Run failed for tag $tag"
        }
    }
}

$summary = Import-Csv $MetricsCsv |
    ForEach-Object {
        $_ | Add-Member -NotePropertyName clustering_ms_num -NotePropertyValue ([double]$_.clustering_ms) -PassThru |
             Add-Member -NotePropertyName total_ms_num -NotePropertyValue ([double]$_.total_ms) -PassThru |
             Add-Member -NotePropertyName inertia_num -NotePropertyValue ([double]$_.inertia) -PassThru
    } |
    Group-Object {
        if ($_.tag -match "_run\d+$") {
            $_.tag -replace "_run\d+$", ""
        } else {
            $_.tag
        }
    } |
    ForEach-Object {
        $group = $_.Group
        [PSCustomObject]@{
            case_tag = $_.Name
            runs = $group.Count
            avg_clustering_ms = [Math]::Round((($group | Measure-Object -Property clustering_ms_num -Average).Average), 3)
            avg_total_ms = [Math]::Round((($group | Measure-Object -Property total_ms_num -Average).Average), 3)
            min_total_ms = [Math]::Round((($group | Measure-Object -Property total_ms_num -Minimum).Minimum), 3)
            max_total_ms = [Math]::Round((($group | Measure-Object -Property total_ms_num -Maximum).Maximum), 3)
            avg_inertia = [Math]::Round((($group | Measure-Object -Property inertia_num -Average).Average), 3)
        }
    }

$summary | Export-Csv -NoTypeInformation -Path $SummaryCsv
$summary | Format-Table -AutoSize

Write-Host ""
Write-Host "Detailed metrics: $MetricsCsv"
Write-Host "Summary metrics:  $SummaryCsv"
