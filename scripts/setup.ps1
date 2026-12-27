# Portable Windows PowerShell 5.1 setup. No global packages or persistent settings.
[CmdletBinding()]
param(
    [switch] $CheckOnly,
    [ValidateSet('PyPI','Tsinghua')] [string] $Index = 'PyPI'
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $root 'runtime\python'
$python = Join-Path $runtime 'python.exe'
$site = Join-Path $runtime 'Lib\site-packages'
$downloads = Join-Path $root 'cache\downloads'
$pythonPath = @('python311.zip', '.', 'Lib\site-packages', '..\..', 'import site')
$source = if ($Index -eq 'Tsinghua') { 'https://pypi.tuna.tsinghua.edu.cn/simple' } else { 'https://pypi.org/simple' }

function Test-RecutHash([string]$Path, [string]$Digest) {
    return (Test-Path -LiteralPath $Path -PathType Leaf) -and
        ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $Digest)
}

function Get-RecutArchive([string]$Name, [string]$Url, [string]$Digest) {
    $file = Join-Path $downloads $Name
    if (Test-RecutHash $file $Digest) { return $file }
    if ($CheckOnly) { throw "Missing or invalid archive: $Name" }
    [void][IO.Directory]::CreateDirectory($downloads)
    $part = "$file.$([Guid]::NewGuid().ToString('N')).part"
    Write-Host "Fetching $Name"
    try {
        if (Get-Command curl.exe -CommandType Application -ErrorAction SilentlyContinue) {
            & curl.exe -q --fail --show-error --silent --location --proto '=https' --retry 2 --connect-timeout 20 --max-time 300 --output $part $Url
            if ($LASTEXITCODE -ne 0) { throw "Download failed: $Name" }
        } else {
            Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $part -TimeoutSec 300
        }
        if (-not (Test-RecutHash $part $Digest)) { throw "Checksum mismatch: $Name" }
        Move-Item -LiteralPath $part -Destination $file -Force
        return $file
    } finally {
        if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force }
    }
}

function Expand-RecutArchive([string]$File, [string]$Folder) {
    # Overlay only members of the verified zip. Do not delete an existing runtime.
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $base = [IO.Path]::GetFullPath($Folder) + '\'
    $zip = [IO.Compression.ZipFile]::OpenRead($File)
    try {
        foreach ($item in $zip.Entries) {
            if (-not $item.Name) { continue }
            $dest = [IO.Path]::GetFullPath([IO.Path]::Combine($base, $item.FullName))
            if (-not $dest.StartsWith($base, [StringComparison]::OrdinalIgnoreCase)) {
                throw 'Archive path outside the local runtime'
            }
            [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($dest))
            [IO.Compression.ZipFileExtensions]::ExtractToFile($item, $dest, $true)
        }
    } finally { $zip.Dispose() }
}

function Test-RecutPython {
    foreach ($name in @('python.exe','python311.dll','python311.zip','python311._pth','_sqlite3.pyd','_ssl.pyd')) {
        if (-not (Test-Path -LiteralPath (Join-Path $runtime $name) -PathType Leaf)) { return $false }
    }
    $lines = Get-Content -LiteralPath (Join-Path $runtime 'python311._pth') -Encoding ASCII
    if (($lines -join '|') -ne ($pythonPath -join '|')) { return $false }
    & $python -B -X utf8 -c 'import sys, ssl, sqlite3, ctypes; sys.exit(int(sys.version_info[:3] != (3,11,9) or sys.maxsize < 2**32))'
    return ($LASTEXITCODE -eq 0)
}

function Test-RecutPip {
    if (-not (Test-Path -LiteralPath (Join-Path $site 'pip\__init__.py'))) { return $false }
    & $python -B -X utf8 -c "import sys,pip;sys.exit(int(pip.__version__ != '25.1.1'))"
    return ($LASTEXITCODE -eq 0)
}

# First compare versions. Only test imports after all dependencies are present,
# to avoid reinstalling a healthy package because one dependency was missing.
$inspectPackages = @'
import importlib, importlib.metadata as md, pathlib, re
from pathlib import Path
specs = [s.strip() for s in Path('requirements.txt').read_text(encoding='utf-8-sig').splitlines()
         if s.strip() and not s.lstrip().startswith('#')]
bad = []
for spec in specs:
    if not re.fullmatch(r'[A-Za-z0-9_.-]+==[A-Za-z0-9_.+-]+', spec):
        raise ValueError('Expected a pinned package: ' + spec)
    name, want = spec.split('==')
    try:
        if md.version(name) != want:
            bad.append(spec)
    except md.PackageNotFoundError:
        bad.append(spec)
if not bad:
    for spec in specs:
        name = spec.split('==')[0]
        try:
            aliases = {'opencv-python-headless': 'cv2', 'webrtcvad-wheels': 'webrtcvad'}
            module = importlib.import_module(aliases.get(name, name.replace('-', '_')))
            if not Path(module.__file__).resolve().is_relative_to(Path('runtime/python').resolve()):
                raise ImportError(name)
            if name == 'imageio-ffmpeg':
                import subprocess
                exe = next((Path(module.__file__).parent / 'binaries').glob('ffmpeg-*.exe'))
                subprocess.run([str(exe), '-version'], check=True, capture_output=True, timeout=12)
        except Exception:
            bad.append(spec)
for spec in bad:
    print(spec)
'@

$vars = @{
    TEMP='cache\temp'; TMP='cache\temp'; TMPDIR='cache\temp'; PIP_CACHE_DIR='cache\pip'
    HF_HOME='cache\huggingface'; TORCH_HOME='cache\torch'; XDG_CACHE_HOME='cache\xdg'
    npm_config_cache='cache\npm'; PYTHONPYCACHEPREFIX='cache\pycache'
}
foreach ($key in @($vars.Keys)) { $vars[$key] = Join-Path $root $vars[$key] }
$vars += @{
    PYTHONDONTWRITEBYTECODE='1'; PYTHONNOUSERSITE='1'; OPENCV_OPENCL_CACHE_ENABLE='0'
    OPENCV_OPENCL_RUNTIME='disabled'; PIP_CONFIG_FILE='nul'; PIP_DISABLE_PIP_VERSION_CHECK='1'
    OPENBLAS_NUM_THREADS='1'; OMP_NUM_THREADS='2'
}
$saved = @{}
$status = 0
Push-Location -LiteralPath $root
try {
    foreach ($key in $vars.Keys) {
        $saved[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $vars[$key], 'Process')
    }
    if (-not $CheckOnly) { [void][IO.Directory]::CreateDirectory($env:TEMP) }
    if (-not [Environment]::Is64BitOperatingSystem) { throw 'Requires 64-bit Windows.' }
    foreach ($file in @('requirements.txt','frontend\vendor\vue.js','models\face\fetch_models.py')) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing project file: $file" }
    }
    Write-Host '[1/4] Portable Python 3.11.9'
    if (-not (Test-RecutPython)) {
        if ($CheckOnly) { throw 'Portable Python is missing or invalid. Run setup.bat to repair.' }
        $zip = Get-RecutArchive 'py311.zip' 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip' '009D6BF7E3B2DDCA3D784FA09F90FE54336D5B60F0E0F305C37F400BF83CFD3B'
        Expand-RecutArchive $zip $runtime
        [void][IO.Directory]::CreateDirectory($site)
        [IO.File]::WriteAllLines((Join-Path $runtime 'python311._pth'), [string[]]$pythonPath, [Text.Encoding]::ASCII)
        if (-not (Test-RecutPython)) { throw 'Could not initialize portable Python.' }
    }
    Write-Host '[2/4] Project-local pip 25.1.1'
    if (-not (Test-RecutPip)) {
        if ($CheckOnly) { throw 'Missing pip 25.1.1. Run setup.bat to repair.' }
        # Published URL and SHA-256 from https://pypi.org/pypi/pip/25.1.1/json
        $wheel = Get-RecutArchive 'pip-25.1.1-py3-none-any.whl' 'https://files.pythonhosted.org/packages/29/a2/d40fb2460e883eca5199c62cfc2463fd261f760556ae6290f88488c362c0/pip-25.1.1-py3-none-any.whl' '2913a38a2abf4ea6b64ab507bd9e967f3b53dc1ede74b01b0931e1ce548751af'
        Expand-RecutArchive $wheel $site
        if (-not (Test-RecutPip)) { throw 'Could not initialize pip.' }
    }
    Write-Host '[3/4] Pinned runtime packages and FFmpeg'
    for ($round=0; $round -le 2; $round++) {
        $missing = @(& $python -B -X utf8 -c $inspectPackages)
        if ($LASTEXITCODE -ne 0) { throw 'Failed to inspect installed packages.' }
        if ($missing.Count -eq 0) { break }
        if ($CheckOnly -or $round -eq 2) { throw "Missing or invalid packages: $($missing -join ', ')" }
        Write-Host "Repairing: $($missing -join ', ')"
        & $python -B -X utf8 -m pip --isolated --disable-pip-version-check --cache-dir $env:PIP_CACHE_DIR install --no-input --no-compile --only-binary=:all: --no-deps --target $site --upgrade --index-url $source @missing
        if ($LASTEXITCODE -ne 0) { throw "Package installation failed via $Index." }
    }
    Write-Host '[4/4] Offline face, body, speaker and OCR model checksums'
    & $python -B -X utf8 'models\face\fetch_models.py' --check
    if ($LASTEXITCODE -ne 0) {
        if ($CheckOnly) { throw 'Missing or invalid weights. Run setup.bat to repair.' }
        & $python -B -X utf8 'models\face\fetch_models.py'
        if ($LASTEXITCODE -ne 0) { throw 'Model download or verification failed.' }
    }
    & $python -B -X utf8 'models\body\fetch_models.py' --check
    if ($LASTEXITCODE -ne 0) {
        if ($CheckOnly) { throw 'Missing or invalid body weights. Run setup.bat to repair.' }
        & $python -B -X utf8 'models\body\fetch_models.py'
        if ($LASTEXITCODE -ne 0) { throw 'Body model download or verification failed.' }
    }
    foreach ($model in @('voice','ocr')) {
        $fetch = "models\$model\fetch.py"
        & $python -B -X utf8 $fetch --check
        if ($LASTEXITCODE -ne 0) {
            if ($CheckOnly) { throw "Missing or invalid $model weights. Run setup.bat to repair." }
            & $python -B -X utf8 $fetch
            if ($LASTEXITCODE -ne 0) { throw "$model model download or verification failed." }
        }
    }
    # An optional detector must never block startup or the offline check.
    try {
        $headFetch = 'models\head\fetch.py'
        if (-not (Test-Path -LiteralPath $headFetch -PathType Leaf)) { throw "Missing $headFetch" }
        if ($CheckOnly) {
            & $python -B -X utf8 $headFetch --check
        } else {
            & $python -B -X utf8 $headFetch
        }
        if ($LASTEXITCODE -ne 0) { throw 'Run setup.bat to retry.' }
    } catch {
        Write-Warning "Optional head detector unavailable. Continuing with standard detection. $($_.Exception.Message)"
    }
    Write-Host 'ReCut is ready. Run start.bat to launch.'
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    $status = 1
} finally {
    foreach ($key in $saved.Keys) {
        [Environment]::SetEnvironmentVariable($key, $saved[$key], 'Process')
    }
    Pop-Location
}
exit $status
