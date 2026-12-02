# Creates a locally-trusted HTTPS certificate for the laptop's LAN IP with mkcert.
# Phones need HTTPS for camera / GPS / motion sensors.
#   winget install FiloSottile.mkcert   (or: choco install mkcert)
#   powershell -ExecutionPolicy Bypass -File backend\scripts\make_certs.ps1
$ip = (Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.InterfaceAlias -match 'Wi-Fi|Ethernet' -and $_.IPAddress -notlike '169.*' } | Select-Object -First 1).IPAddress
Write-Host "LAN IP: $ip"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force -Path "$root\certs" | Out-Null
mkcert -install
mkcert -key-file "$root\certs\key.pem" -cert-file "$root\certs\cert.pem" $ip localhost 127.0.0.1
Write-Host "Root CA (install on phones to avoid warnings): $(mkcert -CAROOT)\rootCA.pem"
Write-Host "Phone URL: https://$($ip):8000/sensor/?token=<device token>"
