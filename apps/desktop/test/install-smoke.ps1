param(
  [Parameter(Mandatory = $true)][string]$Installer,
  [switch]$Keep
)

# Prove the artifact a user installs, not the unpacked build: silent-install
# into a throwaway prefix, run the installed self-test without any system Node,
# then train two peers and resume through the installed resources/core.
$ErrorActionPreference = "Stop"
$installerPath = (Resolve-Path -LiteralPath $Installer).Path
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\..\..")).Path
$prefix = Join-Path $env:TEMP ("p2paai-installed-" + [guid]::NewGuid().ToString("N"))
$uninstaller = Join-Path $prefix "Uninstall P2P-AAI.exe"

# The artifact must be built from this source, not left over from an older
# checkout. The packaged core is the file set that actually runs at start-up.
$newestSource = Get-ChildItem -LiteralPath (Join-Path $repoRoot "packages\core\src"), (Join-Path $repoRoot "apps\desktop\src") -Recurse -File |
  Sort-Object LastWriteTimeUtc |
  Select-Object -Last 1
$installerItem = Get-Item -LiteralPath $installerPath
if ($installerItem.LastWriteTimeUtc -lt $newestSource.LastWriteTimeUtc) {
  throw "the installer is older than $($newestSource.FullName); run bun run dist:win first"
}

# Never let an external runtime override make this proof pass: the installed
# app must use its own Electron Node, not `node` from PATH or ALPHAAI_NODE.
$savedAlphaNode = $env:ALPHAAI_NODE
$savedWeftNode = $env:WEFT_NODE
$env:ALPHAAI_NODE = $null
$env:WEFT_NODE = $null

Write-Host "installer: $installerPath"
Write-Host "source:    $($newestSource.FullName)"
Write-Host "prefix:    $prefix"
$install = Start-Process -FilePath $installerPath -ArgumentList '/S', "/D=$prefix" -Wait -PassThru
if ($install.ExitCode -ne 0) {
  throw "installer exited $($install.ExitCode)"
}

try {
  $app = Join-Path $prefix "P2P-AAI.exe"
  if (-not (Test-Path -LiteralPath $app)) {
    throw "the installed app has no P2P-AAI.exe"
  }

  # The installer must have shipped every current core file, byte for byte.
  $repoCore = Join-Path $repoRoot "packages\core\src"
  $installedCore = Join-Path $prefix "resources\core\src"
  if (-not (Test-Path -LiteralPath $installedCore)) {
    throw "the installed app has no resources/core/src"
  }
  $repoFiles = Get-ChildItem -LiteralPath $repoCore -Recurse -File
  $installedFiles = Get-ChildItem -LiteralPath $installedCore -Recurse -File
  if ($repoFiles.Count -ne $installedFiles.Count) {
    throw "installed core has $($installedFiles.Count) files, source has $($repoFiles.Count)"
  }
  $installedByPath = @{}
  foreach ($file in $installedFiles) {
    $relative = $file.FullName.Substring($installedCore.Length + 1)
    $installedByPath[$relative] = $file
  }
  foreach ($file in $repoFiles) {
    $relative = $file.FullName.Substring($repoCore.Length + 1)
    if (-not $installedByPath.ContainsKey($relative)) {
      throw "installed core is missing $relative"
    }
    $sourceHash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
    $installedHash = (Get-FileHash -LiteralPath $installedByPath[$relative].FullName -Algorithm SHA256).Hash
    if ($sourceHash -ne $installedHash) {
      throw "installed core has a stale $relative"
    }
  }
  Write-Host "core:      $($repoFiles.Count) files match the installed resources/core"

  # The packaged app carries its own Node (Electron), so this must pass with
  # no `node` on PATH; keep PowerShell available for the child-process check.
  $savedPath = $env:PATH
  try {
    $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot\System32\WindowsPowerShell\v1.0"
    # A Windows GUI executable is asynchronous under `&`; wait for its real
    # exit code instead of reading a blank $LASTEXITCODE.
    $test = Start-Process -FilePath $app -ArgumentList '--self-test' -Wait -PassThru -NoNewWindow
    if ($test.ExitCode -ne 0) {
      throw "the installed self-test exited $($test.ExitCode)"
    }
  } finally {
    $env:PATH = $savedPath
  }

  # The training/resume harness uses only the installed app as its Node.
  & node (Join-Path $PSScriptRoot "installed-smoke.mjs") $prefix
  if ($LASTEXITCODE -ne 0) {
    throw "the installed training smoke exited $LASTEXITCODE"
  }
  Write-Host "installer smoke ok"
} finally {
  if (-not $Keep) {
    if (Test-Path -LiteralPath $uninstaller) {
      $remove = Start-Process -FilePath $uninstaller -ArgumentList '/S' -Wait -PassThru
      if ($remove.ExitCode -ne 0) {
        Write-Warning "the uninstaller exited $($remove.ExitCode)"
      }
    }
    if (Test-Path -LiteralPath $prefix) {
      Remove-Item -LiteralPath $prefix -Recurse -Force -ErrorAction SilentlyContinue
    }
  }
  if ($null -eq $savedAlphaNode) { Remove-Item Env:ALPHAAI_NODE -ErrorAction SilentlyContinue }
  else { $env:ALPHAAI_NODE = $savedAlphaNode }
  if ($null -eq $savedWeftNode) { Remove-Item Env:WEFT_NODE -ErrorAction SilentlyContinue }
  else { $env:WEFT_NODE = $savedWeftNode }
}
