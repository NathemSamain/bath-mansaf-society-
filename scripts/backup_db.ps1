<#
.SYNOPSIS
    Back up the data in the LOCAL Supabase copy to backups\db_YYYY-MM-DD.sql.

.DESCRIPTION
    Runs `supabase db dump --data-only --schema public --use-copy` against the
    local stack (127.0.0.1:54322). It never passes --remote, so it cannot touch
    the hosted project. The output has the same format as local_data_dump.sql:
    public-schema data only, as COPY blocks. The schema itself lives in
    supabase\migrations.

    If today's file already exists, the new backup is written to
    db_YYYY-MM-DD_HHmmss.sql instead, so a backup is never overwritten.
    backups\ is gitignored.

    Restore a backup into the local copy (it applies pending migrations, then
    reloads the file in one transaction):
        powershell -ExecutionPolicy Bypass -File scripts\refresh_local_db.ps1 -DumpFile backups\db_YYYY-MM-DD.sql

    Prerequisites: Docker Desktop running and the local stack started
    (npx.cmd supabase start).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\backup_db.ps1
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$RepoRoot = Split-Path -Parent $PSScriptRoot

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

Push-Location $RepoRoot
try {
    $container = Get-DbContainer

    $backupDir = Join-Path $RepoRoot 'backups'
    New-Item -ItemType Directory -Force -Path $backupDir | Out-Null
    $file = Join-Path $backupDir ('db_{0}.sql' -f (Get-Date -Format 'yyyy-MM-dd'))
    if (Test-Path $file) {
        $file = Join-Path $backupDir ('db_{0}.sql' -f (Get-Date -Format 'yyyy-MM-dd_HHmmss'))
    }

    Write-Host "Backing up local public-schema data to $file"
    # No --remote: the target is the local stack. Written to .partial first and
    # renamed only when complete (a complete dump ends with "RESET ALL;").
    $partial = "$file.partial"
    npx.cmd supabase db dump --data-only --schema public --use-copy -f $partial
    Assert-ExitCode 'supabase db dump (local)'
    $tail = @(Get-Content $partial -Tail 5 | Where-Object { $_.Trim() })
    if ($tail.Count -eq 0 -or $tail[-1].Trim() -ne 'RESET ALL;') {
        throw "$partial does not end with 'RESET ALL;'; the backup is incomplete."
    }
    Move-Item -Force $partial $file

    $migration = docker exec $container psql -U postgres -d postgres -X -tA `
        -c 'SELECT max(version) FROM supabase_migrations.schema_migrations'
    Assert-ExitCode 'Reading the latest migration version'

    $counts = docker exec $container psql -U postgres -d postgres -X -tA -F ' ' -c @'
SELECT table_name,
       (xpath('/row/c/text()', query_to_xml(
           format('SELECT count(*) AS c FROM public.%I', table_name), false, true, '')))[1]::text
FROM information_schema.tables
WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
ORDER BY table_name
'@
    Assert-ExitCode 'Counting rows'

    $mb = [math]::Round((Get-Item $file).Length / 1MB, 1)
    Write-Host ''
    Write-Host "Backup written: $file ($mb MB)"
    Write-Host "Schema: supabase\migrations up to $migration"
    Write-Host 'Rows per table at backup time:'
    $counts | ForEach-Object { Write-Host "  $_" }
}
finally {
    Pop-Location
}
