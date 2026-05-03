# NIM Bridge Launcher
# Run this script once in any PowerShell terminal to load the bridge functions.
# Usage: .\nim-start.ps1

. $PROFILE

Write-Host ""
Write-Host "======================================" -ForegroundColor Cyan
Write-Host "  NVIDIA NIM Bridge Loaded!" -ForegroundColor Cyan
Write-Host "======================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Available commands:" -ForegroundColor Yellow
Write-Host "  Start-NimProxy  - Opens a new window running the LiteLLM proxy" -ForegroundColor Green
Write-Host "  claude-nim      - Launches Claude CLI via the NIM bridge" -ForegroundColor Green
Write-Host ""
Write-Host "Quick start:" -ForegroundColor Yellow
Write-Host "  1. Run: Start-NimProxy  (opens proxy in new window)" -ForegroundColor White
Write-Host "  2. Wait ~5 seconds for it to start" -ForegroundColor White
Write-Host "  3. Run: claude-nim" -ForegroundColor White
Write-Host ""
