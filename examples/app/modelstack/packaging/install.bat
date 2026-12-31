@echo off
rem one-click installer for Windows hosts
setlocal
cd /d "%~dp0"

set "BUNDLE=com.hm_cannlocal.modelservicemgr"
set "ABILITY=EntryAbility"
set "HAP=%~1"
if "%HAP%"=="" set "HAP=entry-default-signed.hap"
if not exist "%HAP%" (
  echo [ERROR] HAP not found: "%HAP%"
  pause
  exit /b 1
)

if defined HDC goto :find_target
where hdc >nul 2>nul
if not errorlevel 1 (
  set "HDC=hdc"
  goto :find_target
)
for /d %%D in ("%LOCALAPPDATA%\Huawei\Sdk\openharmony\*") do (
  if exist "%%~fD\toolchains\hdc.exe" set "HDC=%%~fD\toolchains\hdc.exe"
)
if not defined HDC if exist "C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe" set "HDC=C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe"
if not defined HDC (
  echo [ERROR] hdc not found. Install DevEco Studio or HarmonyOS Command Line Tools,
  echo         add its toolchains directory to PATH, or set HDC=C:\path\to\hdc.exe
  pause
  exit /b 1
)

:find_target
set "HDCOPT="
if defined TARGET set "HDCOPT=-t %TARGET%"

echo == devices ==
"%HDC%" list targets

echo == install ==
"%HDC%" %HDCOPT% install -r "%HAP%"
if errorlevel 1 (
  echo.
  echo [ERROR] Install failed. Common causes:
  echo   1. This device UDID is not in the debug signing profile whitelist.
  echo      Get UDID with: hdc shell bm get --udid  then re-sign (see README.md).
  echo   2. Developer mode / USB debugging is not enabled or not authorized.
  echo   3. Device is not HarmonyOS 6.1.0 (API 23)+ / arm64 / 2in1^|tablet.
  echo      If several devices are connected, set TARGET=serial and run again.
  pause
  exit /b 1
)

if "%NO_START%"=="1" (
  echo Installed. Skipping launch because NO_START=1.
  pause
  exit /b 0
)

echo == start ==
"%HDC%" %HDCOPT% shell aa start -a %ABILITY% -b %BUNDLE%
if errorlevel 1 (
  echo Installed, but auto-launch failed. Unlock the device and retry:
  echo   "%HDC%" %HDCOPT% shell aa start -a %ABILITY% -b %BUNDLE%
  pause
  exit /b 1
)

echo Done.
pause
