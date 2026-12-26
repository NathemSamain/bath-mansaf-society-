<#
.SYNOPSIS
    Replace the data in the LOCAL Supabase copy with a fresh dump of the hosted
    project's data (or with a backup file).

.DESCRIPTION
    Hosted project (yfejnmywkimfealcfuud), read-only:
        npx.cmd supabase db dump --remote --data-only --schema public --use-copy -f <temp file>
    This is the only command here that uses --remote. Nothing writes to the
    hosted project, and .env is never changed. --use-copy streams each table
    with COPY: about 75 s, against about 8 min for row-by-row INSERTs, which are
    fetched 100 rows per round trip and can lose the connection part-way. The
    dump is retried up to 3 times and checked for its final "RESET ALL;" line.
    Only a complete dump replaces local_data_dump.sql, so a failed dump leaves
    the previous file and the local DB as they were.

    Local stack (127.0.0.1:54322):
      1. Backs up the current local data with backup_db.ps1 (skip with -NoBackup).
      2. Applies pending migrations (npx.cmd supabase migration up; local by default).
      3. Loads the dump in ONE psql transaction with ON_ERROR_STOP:
           TRUNCATE every public table; SET session_replication_role = replica;
           load the dump.
         If anything fails, the transaction rolls back and the local data stays
         as it was.
      4. Compares row counts per public table: hosted (REST API with the
         credentials in -HostedEnvFile, default .env) vs local (SQL count(*)).
         Exits with code 1 on any mismatch.

    -DumpFile loads an existing file instead of dumping the hosted project,
    e.g. to restore a backup from backup_db.ps1. The hosted comparison is
    skipped then, because the file is not expected to match hosted.

    Prerequisites:
      - Docker Desktop running; local stack started (npx.cmd supabase start).
      - For a hosted dump: npx.cmd supabase login done once, and the project
        linked (npx.cmd supabase link --project-ref yfejnmywkimfealcfuud).

    After the final switch, when .env points at the local copy, keep the
    hosted URL and key in another file and pass it with -HostedEnvFile. If
    that file does not point at the hosted project, the comparison is skipped.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\refresh_local_db.ps1
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\refresh_local_db.ps1 -DumpFile backups\db_2026-12-26.sql
#>
[CmdletBinding()]
param(
    # Load this file instead of dumping the hosted project (e.g. a backup).
    [string]$DumpFile,
    # Skip the backup of the current local data.
    [switch]$NoBackup,
    # Env file holding the HOSTED SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY,
    # used only for the row-count comparison.
    [string]$HostedEnvFile = '.env'
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$ExpectedProjectRef = 'yfejnmywkimfealcfuud'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$CountSql = @'
SELECT table_name,
       (xpath('/row/c/text()', query_to_xml(
           format('SELECT count(*) AS c FROM public.%I', table_name), false, true, '')))[1]::text
FROM information_schema.tables
WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
ORDER BY table_name
'@

function Assert-ExitCode([string]$What) {
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)." }
}

function Get-DbContainer {
    $config = Get-Content (Join-Path $RepoRoot 'supabase\config.jsonc') -Raw
    if ($config -notmatch '"project_id"\s*:\s*"([^"]+)"') {
        throw 'project_id not found in supabase\config.jsonc.'
    }
    $name = "supabase_db_$($Matches[1])"
    $running = docker ps --filter "name=^$name$" --format '{{.Names}}'
    if ($running -ne $name) {
        throw "Local DB container $name is not running. Start it with: npx.cmd supabase start"
    }
    return $name
}

function Assert-LinkedToHosted {
    $refFile = Join-Path $RepoRoot 'supabase\.temp\project-ref'
    if (-not (Test-Path $refFile)) {
        throw "Project not linked. Run: npx.cmd supabase link --project-ref $ExpectedProjectRef"
    }
    $ref = (Get-Content $refFile -Raw).Trim()
    if ($ref -ne $ExpectedProjectRef) {
        throw "Linked to '$ref', expected '$ExpectedProjectRef'. Re-link before refreshing."
    }
}

function Test-DumpComplete([string]$Path) {
    # supabase db dump ends a complete dump with "RESET ALL;"; a cut-off dump does not.
    if (-not (Test-Path $Path)) { return $false }
    $tail = @(Get-Content $Path -Tail 5 | Where-Object { $_.Trim() })
    return ($tail.Count -gt 0 -and $tail[-1].Trim() -eq 'RESET ALL;')
}

function Read-EnvFile([string]$Path) {
    $values = @{}
    foreach ($line in Get-Content $Path) {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') {
            $values[$Matches[1]] = $Matches[2].Trim().Trim('"').Trim("'")
        }
    }
    return $values
}

function Get-LocalCounts([string]$Container) {
    $rows = docker exec $Container psql -U postgres -d postgres -X -tA -F '|' -c $CountSql
    Assert-ExitCode 'Counting local rows'
    $counts = [ordered]@{}
    foreach ($row in $rows) {
        if ($row) { $name, $n = $row -split '\|'; $counts[$name] = [long]$n }
    }
    return $counts
}

function Get-HostedCount([string]$Url, [string]$Key, [string]$Table) {
    $headers = @{ apikey = $Key; Prefer = 'count=exact' }
    if ($Key.StartsWith('eyJ')) { $headers['Authorization'] = "Bearer $Key" }
    $response = Invoke-WebRequest -UseBasicParsing -Method Head `
        -Uri "$Url/rest/v1/${Table}?select=*" -Headers $headers
    # Content-Range looks like "0-0/40380" or "*/0".
    $range = @($response.Headers['Content-Range'])[0]
    $total = ($range -split '/')[-1]
    return [long]$total
}

Push-Location $RepoRoot
try {
    $container = Get-DbContainer

    # 1. Get the dump: from the hosted project (read-only), or an existing file.
    if ($DumpFile) {
        $dumpPath = (Resolve-Path $DumpFile).Path
        Write-Host "Using existing dump file: $dumpPath"
        if (-not (Test-DumpComplete $dumpPath)) {
            throw "$dumpPath does not end with 'RESET ALL;'; it looks truncated. Nothing was changed."
        }
    }
    else {
        Assert-LinkedToHosted
        $dumpPath = Join-Path $RepoRoot 'local_data_dump.sql'
        $tempDump = Join-Path ([IO.Path]::GetTempPath()) 'refresh_local_db_dump.sql'
        $attempts = 3
        $complete = $false
        for ($attempt = 1; $attempt -le $attempts -and -not $complete; $attempt++) {
            Write-Host "Dumping hosted public-schema data (read-only), attempt $attempt of $attempts"
            npx.cmd supabase db dump --remote --data-only --schema public --use-copy -f $tempDump
            $complete = ($LASTEXITCODE -eq 0) -and (Test-DumpComplete $tempDump)
            if (-not $complete) { Write-Warning "Dump attempt $attempt failed or is incomplete." }
        }
        if (-not $complete) {
            Remove-Item $tempDump -ErrorAction SilentlyContinue
            throw "Hosted dump failed $attempts times. local_data_dump.sql and the local DB are unchanged."
        }
        Move-Item -Force $tempDump $dumpPath
        Write-Host "Saved complete dump to $dumpPath"
    }

    # 2. Back up what is in the local copy now.
    if (-not $NoBackup) {
        & (Join-Path $PSScriptRoot 'backup_db.ps1')
    }

    # 3. Bring the local schema up to date (local only; no --remote).
    Write-Host 'Applying pending migrations to the local DB'
    npx.cmd supabase migration up
    Assert-ExitCode 'supabase migration up (local)'

    # 4. Replace the local data in one transaction.
    $tables = docker exec $container psql -U postgres -d postgres -X -tA -c @'
SELECT string_agg(format('public.%I', tablename), ', ' ORDER BY tablename)
FROM pg_tables WHERE schemaname = 'public'
'@
    Assert-ExitCode 'Listing local public tables'
    $containerDump = '/tmp/refresh_local_db_dump.sql'
    docker cp $dumpPath "${container}:$containerDump"
    Assert-ExitCode 'Copying the dump into the DB container'
    try {
        Write-Host 'Loading: TRUNCATE + session_replication_role = replica + dump, one transaction'
        docker exec $container psql -U postgres -d postgres -X -q `
            --single-transaction -v ON_ERROR_STOP=1 `
            -c "TRUNCATE TABLE $tables RESTART IDENTITY CASCADE" `
            -c 'SET session_replication_role = replica' `
            -f $containerDump | Out-Null
        Assert-ExitCode 'Loading the dump (rolled back; local data unchanged)'
    }
    finally {
        docker exec $container rm -f $containerDump | Out-Null
    }

    # 5. Verify row counts.
    $local = Get-LocalCounts $container
    $hosted = $null
    if (-not $DumpFile) {
        $envPath = Join-Path $RepoRoot $HostedEnvFile
        $hostedEnv = if (Test-Path $envPath) { Read-EnvFile $envPath } else { @{} }
        $url = $hostedEnv['SUPABASE_URL']
        $key = $hostedEnv['SUPABASE_SERVICE_ROLE_KEY']
        if ($url -and $key -and $url -match $ExpectedProjectRef) {
            [Net.ServicePointManager]::SecurityProtocol = `
                [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
            $hosted = [ordered]@{}
            foreach ($table in $local.Keys) { $hosted[$table] = Get-HostedCount $url $key $table }
        }
        else {
            Write-Warning "$HostedEnvFile does not hold the hosted project's URL and key; skipping the hosted comparison."
        }
    }

    Write-Host ''
    $mismatch = $false
    if ($hosted) {
        Write-Host ('{0,-22}{1,12}{2,12}  {3}' -f 'table', 'hosted', 'local', 'match')
        foreach ($table in $local.Keys) {
            $same = $hosted[$table] -eq $local[$table]
            if (-not $same) { $mismatch = $true }
            Write-Host ('{0,-22}{1,12}{2,12}  {3}' -f $table, $hosted[$table], $local[$table], $(if ($same) { 'yes' } else { 'NO' }))
        }
    }
    else {
        Write-Host ('{0,-22}{1,12}' -f 'table', 'local')
        foreach ($table in $local.Keys) { Write-Host ('{0,-22}{1,12}' -f $table, $local[$table]) }
    }

    if ($mismatch) {
        Write-Error 'Row counts differ between hosted and local.' -ErrorAction Continue
        exit 1
    }
    Write-Host ''
    Write-Host 'Local copy refreshed.'
}
finally {
    Pop-Location
}
