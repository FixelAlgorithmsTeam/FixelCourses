# ************
# Version 1.2.000	10/12/2026	Royi Avital
# - Validate the folder path (No spaces or non ASCII characters) and warn when long paths are disabled.
# - Set `HOME` to the portable user folder.
# - Fix the parent folder resolution (`Split-Path -LiteralPath -Parent` fails on Windows PowerShell 5.1).
# - Added comment based help.
# Version 1.1.000	31/10/2026	Royi Avital
# - Validate the local micromamba executable and shell hook before reporting success.
# - Use portable user folders with consistent home environment variables.
# - Build paths with JoinPaths and return to the parent folder.
# Version 1.0.000	26/01/2024	Royi Avital
# - First release version.
# ************

<#
.SYNOPSIS
Sets a portable MicroMamba (Conda) environment in the current PowerShell session.

.DESCRIPTION
A stand alone script which resides in the same folder as `micromamba.exe`.
It creates a `User` folder beside itself and redirects the user profile environment variables
(`USERPROFILE`, `HOME`, `APPDATA`, `LOCALAPPDATA`, etc...) into it.
`MAMBA_ROOT_PREFIX` is set to the script folder, hence environments and packages are kept in that folder.
The changes are limited to the current session and its child processes.

The folder path must contain only ASCII letters, digits and `_ - .` (No spaces).
It is recommended to enable long paths support on Windows (See `EnableLongPath.md`).

Expected folder layout:
    <PathPythonMamba>\micromamba.exe
    <PathPythonMamba>\PythonMamba.ps1
    <PathPythonMamba>\PythonMamba.png

.EXAMPLE
Windows Terminal profile command line:
%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe -ExecutionPolicy Bypass -NoExit -File "<PathPythonMamba>\PythonMamba.ps1"

Then activate an environment:
micromamba activate <EnvName>

.NOTES
See `InstallMicroMamba.md` in the FixelCourses repository.
#>

if ([string]::IsNullOrWhiteSpace($env:WT_SESSION)) {
    Write-Warning 'This script is intended to be launched from a Windows Terminal PowerShell profile.'
}

# Joins path components, similar to Python's `os.path.join()`.
function JoinPaths {
    param (
        [Parameter(Mandatory = $true, ValueFromRemainingArguments = $true)]
        [string[]] $PathItems
    )
    [System.IO.Path]::Combine($PathItems)
}

$MicromambaPath = JoinPaths $PSScriptRoot 'micromamba.exe'
if (-not (Test-Path -LiteralPath $MicromambaPath -PathType Leaf -ErrorAction Stop)) {
    throw "Could not find micromamba.exe beside PythonMamba.ps1: $MicromambaPath. Put the executable in the same folder as this script."
}

# Spaces and non ASCII characters in the root prefix break some packages, compilers and activation scripts
if ($PSScriptRoot -notmatch '^[A-Za-z0-9_\-.:\\]+$') {
    throw "The folder path '$PSScriptRoot' contains spaces or non ASCII characters. Move the folder to a path with only ASCII letters, digits and '_ - .' (e.g. 'C:\PythonMamba')."
}

# Long paths are required by some packages
$LongPathsEnabled = Get-ItemPropertyValue -LiteralPath 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name 'LongPathsEnabled' -ErrorAction SilentlyContinue
if ($LongPathsEnabled -ne 1) {
    Write-Warning 'Windows long paths support is disabled. Some packages may fail to install. See EnableLongPath.md.'
}

# Creating Folders
$UserFolder          = JoinPaths $PSScriptRoot 'User'
$UserLocalAppData    = JoinPaths $UserFolder 'AppData' 'Local'
$UserRoamingAppData  = JoinPaths $UserFolder 'AppData' 'Roaming'
$UserDocuments       = JoinPaths $UserFolder 'Documents'
$UserProgramData     = JoinPaths $UserFolder 'ProgramData'
$UserPublic          = JoinPaths $UserFolder 'Public'
$UserFolders = @(
    $UserFolder
    $UserLocalAppData
    $UserRoamingAppData
    $UserDocuments
    $UserProgramData
    $UserPublic
)
New-Item -ItemType Directory -Path $UserFolders -Force -ErrorAction Stop | Out-Null

# Setting Env Variables
$env:ALLUSERSPROFILE = $UserProgramData
$env:APPDATA = $UserRoamingAppData
$env:HOME = $UserFolder
$env:HOMEDRIVE = [System.IO.Path]::GetPathRoot($UserFolder).TrimEnd([System.IO.Path]::DirectorySeparatorChar)
$env:HOMEPATH = $UserFolder.Substring($env:HOMEDRIVE.Length)
$env:LOCALAPPDATA = $UserLocalAppData
$env:ProgramData = $UserProgramData
$env:Public = $UserPublic
$env:USERPROFILE = $UserFolder
$env:MAMBA_ROOT_PREFIX = $PSScriptRoot

# Invoke the hook
$Hook = & $MicromambaPath shell hook -s powershell | Out-String
if ($LASTEXITCODE -ne 0) {
    throw "micromamba shell hook failed with exit code $LASTEXITCODE."
}
if ([string]::IsNullOrWhiteSpace($Hook)) {
    throw 'micromamba returned an empty PowerShell hook.'
}
Invoke-Expression -Command $Hook -ErrorAction Stop
# The PowerShell environment does not need the `activate` command

# Start in the parent folder (The script folder itself when it is a drive root)
$StartFolder = [System.IO.Path]::GetDirectoryName($PSScriptRoot)
if ([string]::IsNullOrEmpty($StartFolder)) {
    $StartFolder = $PSScriptRoot
}
Set-Location -LiteralPath $StartFolder -ErrorAction Stop

Write-Host 'Finished setting Conda (MicroMamba) environment!'